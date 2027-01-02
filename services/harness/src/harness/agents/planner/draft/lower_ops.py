"""Lowers each draft operation to plan steps."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from common.reading.figures import unit_reading
from common.reading.lists import joined

from harness.agents.planner.draft.model import (
    COUNTRY_LEVEL,
    DEFAULT_TOP_N,
    LATEST,
    NO_PARTY,
    PICKED_FIXES,
    PLACE_LEVEL_WORDS,
    SECTOR,
    THRESHOLD,
    TOP_N_OPTIONS,
    VALUE_OPS,
    YEARS,
    Draft,
    Op,
    Party,
    Problem,
    Readings,
    Step,
    Without,
    before_latest,
    inputs,
    threshold_value,
    year_of,
)
from harness.pipeline.results import ProblemCode
from harness.plan.search.breakdowns import BREAKDOWN_CODE_SYSTEMS
from harness.plan.search.families import bound_codes
from harness.plan.terms.parties import (
    BREAKDOWN_WORDS,
    COUNTRY,
    across_party,
    on_side,
    same_party,
    singular,
)
from harness.plan.terms.records import BreakdownDimension, EntityKey, GroupBy, key_phrases


@dataclass
class Lowering:
    draft: Draft
    readings: Readings
    steps: dict[str, Step]
    consumers: dict[str, list[Step]]
    requirements: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    periods: dict[str, tuple[int, int]] = field(default_factory=dict)
    latest: dict[str, int] = field(default_factory=dict)
    # How many latest years each requirement's rows cover, where they rest on a read of them.
    counted: dict[str, int] = field(default_factory=dict)
    newest: Mapping[str, int] = field(default_factory=dict)
    # The step of the program each step the server copied stands for.
    copies: Mapping[str, str] = field(default_factory=dict)
    problems: list[Problem] = field(default_factory=list)
    parties: dict[str, tuple[Party, ...]] = field(default_factory=dict)
    across: dict[str, tuple[str, ...]] = field(default_factory=dict)
    open_reads: set[str] = field(default_factory=set)
    capped: set[str] = field(default_factory=set)
    countries: dict[str, str] = field(default_factory=dict)
    years: dict[str, str] = field(default_factory=dict)
    # The total that answers a step's asks in its place, since the step spans several years.
    outputs: dict[str, str] = field(default_factory=dict)
    # Why each share is keyed on no party, by step id and then by the role left together.
    unkeyed: dict[str, dict[str, str]] = field(default_factory=dict)
    # For each division to make once per member: its side, the side of its whole, the members.
    divided: dict[str, tuple[str, str, tuple[str, ...]]] = field(default_factory=dict)
    sites: dict[str, Site] = field(default_factory=dict)
    used: set[tuple[str, str]] = field(default_factory=set)
    one_total: set[str] = field(default_factory=set)
    ranked: set[str] = field(default_factory=set)

    @classmethod
    def of(cls, draft: Draft, readings: Readings) -> Lowering:
        consumers: dict[str, list[Step]] = {}
        for step in draft.steps:
            for ref in dict.fromkeys(inputs(step)):
                consumers.setdefault(ref, []).append(step)
        steps = {step.id: step for step in draft.steps}
        return cls(draft=draft, readings=readings, steps=steps, consumers=consumers)

    def reads_of(self, step_id: str) -> list[Step]:
        step = self.steps[step_id]
        if step.op is Op.READ:
            return [step]
        found: list[Step] = []
        for ref in inputs(step):
            found += [read for read in self.reads_of(ref) if read not in found]
        return found

    def asks_reached(self, step: Step) -> set[int]:
        asks = set(step.ask)
        for consumer in self.consumers.get(step.id, ()):
            asks |= self.asks_reached(consumer)
        return asks

    def marked(self, asks: Iterable[int]) -> bool:
        asks = list(asks)
        known = self.readings.asks
        return bool(asks) and all(n < len(known) and known[n].across_years for n in asks)

    def year(self, text: str, step: Step, field_name: str, *, latest: int | None) -> int | None:
        """A year as a draft states it: `2019`, `latest` or `5 years before latest`."""
        if (year := year_of(text, latest=latest)) is not None:
            return year
        self.problems.append(
            Problem(
                step.id,
                field_name,
                "bad_year",
                "state a year, 'latest' or 'N years before latest'",
            )
        )
        return None


# How a card switch edits the program: set the step's picked count (`n`), sum or mean of years
# (`years`) or share denominator (`scope`); take a sum out, its two inputs answering its asks
# (`separate`); or lower it again on the user's prices (`prices`).
type Edit = Literal["n", "years", "scope", "separate", "prices"]


@dataclass(frozen=True)
class Site:
    """Where a card switch of one decision slot lands on a program."""

    edit: Edit
    steps: tuple[str, ...]


# The steps whose result is rows of what they read, on the sides those rows are on.
_KEEPS_ROWS = frozenset({Op.FILTER, Op.TOP_N, Op.CHANGE_OVER})


def add(state: Lowering, step: Step, body: dict[str, Any], *, id_: str | None = None) -> None:
    step_id = id_ or step.id
    state.requirements.append({"kind": body.pop("kind"), "id": step_id, **body})
    if step_id not in state.periods:
        source = step.of if step.op is not Op.READ else None
        if source is not None and source in state.periods:
            state.periods[step_id] = state.periods[source]
            state.latest[step_id] = state.latest[source]
            # Two sides counting back from one newest year share the fewer years.
            read = [state.counted[r] for r in requirement_inputs(body) if r in state.counted]
            if read:
                _hold_latest(state, step_id, min(read), latest=state.latest[step_id])


def _hold_latest(state: Lowering, requirement_id: str, last: int, *, latest: int) -> None:
    state.counted[requirement_id] = last
    state.periods[requirement_id] = (latest - last + 1, latest)
    state.latest[requirement_id] = latest


def keep_latest_years(state: Lowering, step: Step, read: str, last: int, *, latest: int) -> str:
    years = free_id(state, f"{read}_years")
    predicates = latest_years(last, latest=latest)
    add(state, step, {"kind": "filter", "input_id": read, "predicates": predicates}, id_=years)
    _hold_latest(state, years, last, latest=latest)
    return years


def derived_breakdown(state: Lowering, read: Step) -> str | None:
    """By sector when `read`, or a step over it, is by sector."""
    if SECTOR in read.across:
        return SECTOR
    if any(_groups_by_sector(consumer) for consumer in state.consumers.get(read.id, ())):
        return SECTOR
    if any(leaves_sector_out(reader) for reader in row_readers(state, read.id)):
        return SECTOR
    return None


def _groups_by_sector(step: Step) -> bool:
    return (step.op in (Op.AGGREGATE, Op.TOP_N) and step.by == SECTOR) or (
        step.op is Op.SHARE_OF_TOTAL and step.over == SECTOR
    )


def leaves_sector_out(step: Step) -> bool:
    return any(one.role == SECTOR for one in step.without)


def row_readers(state: Lowering, step_id: str) -> list[Step]:
    found: list[Step] = []
    for consumer in state.consumers.get(step_id, ()):
        found.append(consumer)
        if consumer.op in _KEEPS_ROWS:
            found += row_readers(state, consumer.id)
    return found


def lists_sectors(state: Lowering, step: Step) -> bool:
    return any(
        (SECTOR in read.across and bool(read.ask))
        or any(
            reader.id != step.id and _groups_by_sector(reader)
            for reader in row_readers(state, read.id)
        )
        for read in state.reads_of(step.id)
    )


def own_read(state: Lowering, step: Step) -> str:
    """The requirement the sum `step` adds up, read for it alone. A sum that leaves out a sector
    reads sectors at the level that one has a row on, which a list over the same read would take
    too.
    """
    assert step.of is not None
    lowered = {requirement["id"]: requirement for requirement in state.requirements}
    shared = input_id(state, step.of)
    chain = [lowered.get(shared)]
    while (last := chain[-1]) is not None and last["kind"] == "filter":
        chain.append(lowered.get(last["input_id"]))
    if last is None or last["kind"] != "dataset":
        return shared
    copy = ""
    for requirement in reversed(chain):
        assert requirement is not None
        held = {**requirement, "id": free_id(state, f"{step.id}_{requirement['id']}")}
        if "input_id" in requirement:
            held["input_id"] = copy
        copy = held["id"]
        state.requirements.append(held)
        _hold_alike(state.periods, requirement["id"], copy)
        _hold_alike(state.latest, requirement["id"], copy)
        _hold_alike(state.counted, requirement["id"], copy)
        _hold_alike(state.parties, requirement["id"], copy)
        _hold_alike(state.across, requirement["id"], copy)
        for marked in (state.open_reads, state.capped):
            if requirement["id"] in marked:
                marked.add(copy)
    return copy


def _hold_alike[T](facts: dict[str, T], held: str, copy: str) -> None:
    if held in facts:
        facts[copy] = facts[held]


def left_out(state: Lowering, step: Step) -> list[dict[str, Any]]:
    """The members aggregate `step` leaves out. One on a side not open is a problem."""
    if not step.without:
        return []
    assert step.of is not None
    held = _sides_by_member(state, step.of)
    stated: list[dict[str, Any]] = []
    for one in step.without:
        side = _left_out_side(held, one)
        if side in held:
            stated += members_stated(state, one.name, side)
            continue
        say = (
            f"{step.of} does not hold each {side} apart, so no total of it can leave out "
            f"{one.name}: {_where_apart(state, step, side)}; a sector takes role sector"
        )
        state.problems.append(Problem(step.id, "without", "side_not_by_member", say))
    return stated


def members_stated(state: Lowering, name: str, side: str) -> list[dict[str, Any]]:
    """The member `name` of `side`, once for each node the user picked for it."""
    stated: dict[str, Any] = {"name": name, "role": side}
    nodes = state.readings.nodes.get(EntityKey(name=name, role=side), ())
    return [stated | {"dcid": node} for node in nodes] or [stated]


def feeds(state: Lowering, step: Step, *ops: Op) -> bool:
    return any(
        consumer.op in ops or feeds(state, consumer, *ops)
        for consumer in state.consumers.get(step.id, ())
    )


def bodies_totalled(state: Lowering, requirement_id: str) -> str:
    """What a step that takes one figure for each period reads in place of `requirement_id`: its
    total per period where it is a filter keeping one name the user picked several nodes for,
    whose rows are apart by body and add up. Else the requirement itself.
    """
    lowered = {requirement["id"]: requirement for requirement in state.requirements}
    kept: list[Mapping[str, Any]] = []
    beneath = lowered.get(requirement_id)
    while beneath is not None and beneath["kind"] == "filter":
        for predicate in beneath["predicates"]:
            kept += predicate.get("members") or ()
        beneath = lowered.get(beneath["input_id"])
    if (
        len({one["name"] for one in kept}) != 1
        or len({one.get("dcid") for one in kept}) < 2
        or not _holds_amounts(lowered, beneath)
    ):
        return requirement_id
    total = {"input_id": requirement_id, "reduction": "sum", "group_by": ["period"]}
    held = {"kind": "aggregate", **total}
    for requirement in state.requirements:
        if {k: v for k, v in requirement.items() if k != "id"} == held:
            return requirement["id"]
    total_id = free_id(state, f"{requirement_id}_total")
    state.requirements.append({"kind": "aggregate", "id": total_id, **total})
    _hold_alike(state.periods, requirement_id, total_id)
    _hold_alike(state.latest, requirement_id, total_id)
    _hold_alike(state.counted, requirement_id, total_id)
    return total_id


def _holds_amounts(
    lowered: Mapping[str, Mapping[str, Any]], requirement: Mapping[str, Any] | None
) -> bool:
    """Whether the rows of `requirement` are amounts of one read, so its members add up."""
    while requirement is not None and requirement["kind"] != "dataset":
        match requirement["kind"]:
            case "filter":
                pass
            case "aggregate" if requirement["reduction"] == "sum":
                pass
            case "growth" if requirement.get("change") == "absolute":
                pass
            case _:
                return False
        requirement = lowered.get(requirement["input_id"])
    return requirement is not None


def _where_apart(state: Lowering, step: Step, side: str) -> str:
    assert step.of is not None
    for read in state.reads_of(step.of):
        if any(_one_side(held, side) for held in _sides_by_member(state, read.id)):
            return f"{read.id} holds them, so take it from {read.id}, before that side is summed"
    return f"read the same measure across {side}"


def _left_out_side(held: Iterable[str], one: Without) -> str:
    return next((side for side in sorted(held) if _one_side(side, one.role)), one.role)


def _one_side(side: str, word: str) -> bool:
    return (
        side == word
        or same_party(side, word)
        or (across_party(side) == "place" and across_party(word) == "place")
    )


def _sides_by_member(state: Lowering, step_id: str) -> set[str]:
    step = state.steps[step_id]
    if step.op in _KEEPS_ROWS:
        assert step.of is not None
        held = _sides_by_member(state, step.of)
        ranked = step.by if step.op is Op.TOP_N else None
        return {side for side in held if ranked is None or _one_side(side, ranked)}
    if step.op is not Op.READ:
        totalled = step.op is Op.AGGREGATE and step.by not in (None, NO_PARTY)
        return {step.by} if totalled and step.by is not None else set()
    named = [party.role or COUNTRY for party in _parties_read(state, step)]
    sides = sides_populated(state, step) | {side for side in named if named.count(side) > 1}
    if step.spec is None or _breaks_down_by_sector(state, step):
        sides.add(SECTOR)
    return sides


def _parties_read(state: Lowering, read: Step) -> Sequence[Party]:
    reading = state.readings.readings.get(read.spec) if read.spec is not None else None
    return read.who if reading is None else reading.parties


def sides_populated(state: Lowering, read: Step) -> set[str]:
    reading = state.readings.readings.get(read.spec) if read.spec is not None else None
    grouped = {p.role or COUNTRY for p in _parties_read(state, read) if p.members}
    return grouped | set(read.across if reading is None else reading.across)


def totals_across(state: Lowering, step: Step, read: Step, side: str) -> bool:
    beneath = [state.steps[ref] for ref in inputs(step) if read in state.reads_of(ref)]
    if step.op is Op.AGGREGATE and beneath and not (step.by and _one_side(side, step.by)):
        return True
    return any(totals_across(state, each, read, side) for each in beneath)


class Held(StrEnum):
    """How a result holds a side: every member of it, the one party a read names there, the
    several it names or lists, or those a filter keeps of an open side."""

    OPEN = "open"
    ONE = "one"
    NAMED = "named"
    KEPT = "kept"


def sides_held(state: Lowering, requirement_id: str) -> dict[str, Held]:
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), {})
    kind, axis = requirement.get("kind"), requirement.get("axis")
    if kind == "dataset":
        held = dict.fromkeys([SECTOR] if "breakdown" in requirement else [], Held.NAMED)
        for party in state.parties.get(requirement_id, ()):
            side = party.role or COUNTRY
            held[side] = Held.NAMED if party.members or side in held else Held.ONE
        opened = [side for side in state.across.get(requirement_id, ()) if side != SECTOR]
        return held | dict.fromkeys(opened, Held.OPEN)
    if kind == "aggregate":
        return _sides_totalled(state, requirement)
    divides = kind in ("share_of", "quotient_of")
    if kind not in ("filter", "growth", "rank") and not (divides and axis is not None):
        return {}
    rows = requirement["numerator"] if divides else requirement
    sides = sides_held(state, rows["input_id"])
    for predicate in requirement.get("predicates") or ():
        sides |= {one["role"]: Held.KEPT for one in predicate.get("members") or ()}
        if predicate["kind"] == "entity_in" and len(predicate["names"]) == 1:
            role = predicate.get("role") or COUNTRY
            groups = {p.name for read in state.parties.values() for p in read if p.members}
            if role in sides and predicate["names"][0] not in groups:
                sides[role] = Held.ONE
    keys = key_phrases(axis)
    return {s: how for s, how in sides.items() if not keys or any(_one_side(s, k) for k in keys)}


def _sides_totalled(state: Lowering, requirement: Mapping[str, Any]) -> dict[str, Held]:
    sides = sides_held(state, requirement["input_id"])
    if "breakdown" in requirement["group_by"]:
        return {side: how for side, how in sides.items() if side == SECTOR}
    if "entity" not in requirement["group_by"]:
        return {}
    if (by := requirement.get("by")) is not None:
        return {side: how for side, how in sides.items() if side == by}
    gone = {one["role"] for one in requirement.get("without") or ()}
    return {s: how for s, how in sides.items() if how is not Held.OPEN and s not in gone}


def _side_among(sides: Collection[str], word: str) -> str:
    for names in (_one_side, _on_flow_side):
        if (found := [side for side in sides if names(side, word)]) and len(found) == 1:
            return found[0]
    return next(iter(sides)) if len(sides) == 1 else word


def _on_flow_side(side: str, word: str) -> bool:
    return word in BREAKDOWN_WORDS and on_side(side, word)


def stated_side(
    state: Lowering,
    requirement_id: str,
    by: str | None,
    *,
    without: Sequence[Mapping[str, Any]] = (),
) -> dict[str, str]:
    """The `by` that totals by side `by` alone. Empty where `entity` gives the same rows."""
    if by is None or by in (NO_PARTY, SECTOR):
        return {}
    sides = sides_held(state, requirement_id)
    if not sides:
        return {}
    side = _side_among([s for s in sides if s != SECTOR], by)
    gone = {one["role"] for one in without}
    kept = {s for s, how in sides.items() if how is not Held.OPEN and s not in gone}
    apart = {s for s in kept if s == side or sides[s] is not Held.ONE}
    return {} if apart == {side} else {"by": side}


def totalled_side(state: Lowering, requirement_id: str) -> str | None:
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None:
        return None
    if requirement["kind"] in ("filter", "rank", "growth"):
        side = totalled_side(state, requirement["input_id"])
    else:
        side = requirement.get("by") if requirement["kind"] == "aggregate" else None
    held = sides_held(state, requirement_id)
    return side if side is not None and held.get(side) is Held.OPEN else None


def place_level() -> dict[str, Any]:
    return {"kind": "place_level", "level": COUNTRY_LEVEL}


def latest_years(last: int, *, latest: int) -> list[dict[str, Any]]:
    """The predicates keeping the `last` latest years. Both ends are stated, since a series can have
    a year after the newest that at least half of the series have.
    """
    return [
        {
            "kind": "period_threshold",
            "op": op,
            "year": latest + offset,
            "rolling": {"anchor": "latest", "offset": offset},
        }
        for op, offset in (("gte", 1 - last), ("lte", 0))
    ]


def input_id(state: Lowering, ref: str) -> str:
    """The requirement a step reads for `ref`: the last filter the server put after it, if any."""
    return state.countries.get(ref) or state.years.get(ref, ref)


def default_decision(
    slot: str,
    *,
    description: str,
    options: list[str],
    chosen: str,
    picked: str | None,
    rationale: str,
    fixes: list[str],
) -> dict[str, Any]:
    """The decision a value left to the server settles: the planner's default or user's pick."""
    theirs = picked == chosen
    return {
        "slot": slot,
        "description": description,
        "options": options,
        "chosen": chosen,
        "resolved_by": "user" if theirs else "planner_default",
        "rationale": "The user picked it." if theirs else rationale,
        "fixes": fixes,
    }


def free_id(state: Lowering, wanted: str, *, also: Iterable[str] = ()) -> str:
    """`wanted`, with underscores after it while the id is taken."""
    taken = set(state.steps) | {r["id"] for r in state.requirements} | set(also)
    while wanted in taken:
        wanted += "_"
    return wanted


def lower_top_n(state: Lowering, step: Step) -> None:
    assert step.of is not None
    source = state.steps[step.of]
    span = state.periods.get(input_id(state, step.of))
    latest = state.latest.get(input_id(state, step.of))
    body: dict[str, Any] = {
        "kind": "rank",
        "input_id": input_id(state, step.of),
        "direction": "lowest_first" if step.how == "lowest" else "highest_first",
        "among": "population",
    }
    marked = state.marked(step.ask)
    if step.by is not None:
        axis, sides = _rank_axis(state, step.of, step.by)
        if axis is None:
            say = (
                f"by takes a side of {step.of}, {joined(sides, conjunction='or')}. The highest or "
                f"lowest year is read off {step.of}'s figure for each year: leave {step.id} out "
                f"and give {step.of} its ask"
            )
            state.problems.append(Problem(step.id, "by", "bad_value", say))
            return
        body["axis"] = axis
    if step.by is not None or source.op is Op.AGGREGATE or marked:
        # Per-unit figures do not add up, so a ranking of a quotient takes each member's mean.
        body["reduction"] = "mean" if _per_unit(state, body["input_id"]) else "sum"
    slot = f"{step.id}_n"
    if step.n is None:
        picked = str(step.picked.n) if step.picked is not None and step.picked.n else None
        if picked is not None:
            state.used.add((step.id, "n"))
        chosen = picked or str(DEFAULT_TOP_N)
        body["limit"] = int(chosen)
        state.sites[slot] = Site("n", (step.id,))
        state.decisions.append(
            default_decision(
                slot,
                description="How many the ranking keeps.",
                options=list(dict.fromkeys([*TOP_N_OPTIONS, chosen])),
                chosen=chosen,
                picked=picked,
                rationale="The question names no number.",
                fixes=[PICKED_FIXES["n"]],
            )
        )
        body["decision_ids"] = [slot]
    elif step.n > 0:
        body["limit"] = step.n
    if step.per_period:
        body["per_period"] = True
    # The years a ranking reads: its `last`, else those the question names (`from` alone runs to the
    # latest year, `to` alone is one year), else every year for an ask marked across years or a
    # per-period ranking, else the latest. Over reads running to the newest data a bound counted
    # from `latest` follows the data; over fixed reads it stays the year it resolves to.
    start = end = None
    bounds: tuple[str | None, str | None] = (None, None)
    if step.of in state.ranked:
        add(state, step, {name: held for name, held in body.items() if name != "reduction"})
        return
    if step.last is not None:
        bounds = (before_latest(step.last - 1), "latest")
        start = state.year(bounds[0], step, "last", latest=latest)
        end = state.year(bounds[1], step, "last", latest=latest)
    elif step.from_ is not None or step.to is not None:
        bounds = (step.from_ or step.to, step.to or "latest")
        start = state.year(bounds[0] or "", step, "from", latest=latest)
        end = state.year(bounds[1] or "", step, "to", latest=latest)
    elif not step.per_period and not marked and span is not None and span[0] != span[1]:
        start = end = latest
        bounds = ("latest", "latest")
    years = (start, end) if start is not None else (span or (None, None))
    summed = body.get("reduction") == "sum" and not step.per_period and years[0] != years[1]
    if summed and holds_rates(state, body["input_id"]):
        # Yearly shares and rates add up to none, so a ranking over years takes their mean too.
        body["reduction"] = "mean"
    if start is not None and end is not None:
        body["window_start"], body["window_end"] = start, end
        if rests_on_open_reads(state, step.of) and (rolling := _rolling(*bounds)) is not None:
            body["rolling"] = rolling
    add(state, step, body)
    if step.last is not None and latest is not None:
        # The ranking keeps the fewer of its latest years and its input's.
        held = state.counted.get(input_id(state, step.of), step.last)
        _hold_latest(state, step.id, min(step.last, held), latest=latest)
        if not step.per_period and step.last > 1:
            one_span(state, step.id)


_TIME_WORDS = frozenset({singular(YEARS), GroupBy.PERIOD.value})


def _rank_axis(state: Lowering, step_id: str, by: str) -> tuple[str | None, tuple[str, ...]]:
    """The side a ranking over `step_id` runs on, beside the sides its reads are on. Where no side
    is named `by` and there is exactly one, that one: a party or a place read member by member
    has no word for it in the draft. `None` for the time axis, or where no one side can stand for
    it.
    """
    names: dict[str, set[str]] = {}
    several: set[str] = set()
    for read in state.reads_of(step_id):
        several |= {*state.across.get(read.id, ())}
        if derived_breakdown(state, read) is not None:
            several.add(SECTOR)
        for party in state.parties.get(read.id, ()):
            side = party.role or "country"
            names.setdefault(side, set()).add(party.name)
            several |= {side} if party.members else set()
    sides = tuple(dict.fromkeys((*names, *sorted(several))))
    if not sides or by in sides:
        return by, sides
    is_side = by == SECTOR or across_party(by) is not None
    timed = singular(by.strip().casefold()) in _TIME_WORDS
    alone = len(sides) == 1 and (sides[0] in several or len(names[sides[0]]) > 1)
    if len(sides) == 1 and (is_side or (alone and not timed)):
        return sides[0], sides
    return by if is_side else None, sides


def rests_on_open_reads(state: Lowering, step_id: str) -> bool:
    if step_id in state.capped:
        return False
    step = state.steps[step_id]
    if step.op is Op.READ:
        return step_id in state.open_reads
    return all(rests_on_open_reads(state, ref) for ref in inputs(step))


def _rolling(start: str | None, end: str | None) -> dict[str, Any] | None:
    """The `rolling` form of a window, `None` where neither bound counts from `latest`."""
    rolling: dict[str, Any] = {}
    for name, text in (("window_start", start), ("window_end", end)):
        if text is not None and (match := LATEST.match(text)) is not None:
            rolling[name] = {"anchor": "latest", "offset": -int(match.group(1) or 0)}
    return rolling or None


def lower_change_over(state: Lowering, step: Step) -> None:
    assert step.of is not None
    read = input_id(state, step.of)
    counted = state.counted.get(read)
    if counted is not None and not _within_counted(state, step, counted):
        return
    if feeds(state, step, Op.SHARE_OF) or feeds(state, step, Op.COMPARE):
        # Totalled before the change, a body with no figure in one of its years still counts in the
        # other, as it does in the totals it is set against.
        read = bodies_totalled(state, read)
    span = state.periods.get(read)
    latest = state.latest.get(read)
    start = span[0] if span is not None else None
    end = span[1] if span is not None else None
    # Over a read of its latest years, a start left out is the first of them and moves with them.
    from_ = step.from_ or (before_latest(counted - 1) if counted is not None else None)
    if from_ is not None:
        start = state.year(from_, step, "from", latest=latest)
    if step.to is not None:
        end = state.year(step.to, step, "to", latest=latest)
    if start is None or end is None:
        state.problems.append(Problem(step.id, "from", "years_unknown", "state from and to"))
        return
    body: dict[str, Any] = {
        "kind": "growth",
        "input_id": read,
        "window_start": start,
        "window_end": end,
    }
    if step.change is not None and step.change != "relative":
        body["change"] = step.change
    # Over reads running to the newest data, an end left out is the newest year and follows it.
    if (
        rests_on_open_reads(state, step.of)
        and (rolling := _rolling(from_, step.to or "latest")) is not None
    ):
        body["rolling"] = rolling
        if step.to is None:
            body["window_end"] = latest
    add(state, step, body)
    one_span(state, step.id)


def _within_counted(state: Lowering, step: Step, counted: int) -> bool:
    """Whether change `step` states no year outside the `counted` latest years its input has, with
    the problem of one that does. A first year of `counted` years before `latest` is the count
    said the other way, so the server leaves it out; any other year is the model's to settle.
    """
    stated = [(name, text) for name, text in (("from", step.from_), ("to", step.to)) if text]
    outside = [
        name
        for name, text in stated
        if (match := LATEST.match(text)) is None or int(match.group(1) or 0) >= counted
    ]
    if not outside:
        return True
    if outside == ["from"] and step.from_ == before_latest(counted):
        fixed = step.model_copy(update={"from_": None})
        state.problems.append(
            Problem(
                step.id,
                "from",
                "field_not_taken",
                f"{step.of} holds its latest {counted} years, and the change runs over them",
                fix=(fixed.model_dump(mode="json", by_alias=True, exclude_defaults=True),),
            )
        )
        return False
    state.problems.append(
        Problem(
            step.id,
            outside[0],
            "years_not_held",
            f"{step.of} holds its latest {counted} years; leave from and to out for the change "
            "over them, or state no last in the read and the years here",
        )
    )
    return False


def one_span(state: Lowering, step_id: str) -> None:
    """Mark `step_id`'s rows as one span each, so no step after it picks a year."""
    state.periods.pop(step_id, None)
    state.latest.pop(step_id, None)
    state.counted.pop(step_id, None)


def same_years(state: Lowering, step: Step, left: str, right: str) -> tuple[str, str]:
    """The inputs a step over two results reads, both totalled over the years where one is."""
    sides = [left, right]
    for index, (side, other) in enumerate(((left, right), (right, left))):
        span = state.periods.get(side)
        if span is None or span[0] == span[1] or other in state.periods:
            continue
        collapsed = next((r for r in state.requirements if r["id"] == other), None)
        if collapsed is None or collapsed["kind"] != "aggregate":
            continue
        total = free_id(state, f"{side}_years")
        group_by = ["entity"] if "entity" in collapsed["group_by"] else []
        kept = stated_side(state, side, collapsed.get("by")) if group_by else {}
        add(
            state,
            step,
            {
                "kind": "aggregate",
                "input_id": side,
                "reduction": collapsed["reduction"],
                "group_by": group_by,
                **kept,
            },
            id_=total,
        )
        one_span(state, total)
        sides[index] = total
    return sides[0], sides[1]


def one_span_when_collapsed(state: Lowering, step: Step) -> None:
    lowered = [
        ref for r in state.requirements if r["id"] == step.id for ref in requirement_inputs(r)
    ]
    if any(ref not in state.periods for ref in (*inputs(step), *lowered)):
        one_span(state, step.id)


def shown_apart(state: Lowering, step: Step) -> None:
    assert step.of is not None and step.with_ is not None
    fix = tuple(
        state.steps[ref]
        .model_copy(update={"ask": tuple(sorted({*state.steps[ref].ask, *step.ask}))})
        .model_dump(mode="json", by_alias=True, exclude_defaults=True)
        for ref in (step.of, step.with_)
    )
    state.problems.append(
        Problem(
            step.id,
            "",
            ProblemCode.USER_PICK_NOT_HELD.value,
            f"The user chose to see the two series side by side; leave {step.id} out, "
            f"and let {step.of} and {step.with_} answer its asks.",
            fix,
        )
    )


def by_sector(step: Step) -> bool:
    return step.op is Op.AGGREGATE and step.by == SECTOR


def add_pooled_share(
    state: Lowering,
    step: Step,
    numerator: str,
    denominator: str,
    *,
    axis: str | list[str],
    over: Mapping[str, list[str]] | None = None,
) -> None:
    """A share of each member of side `axis` in the total over every member. Where a figure for each
    member could divide it instead, the card states the pooled one as a default the user can
    switch. `over` is the share's `over` where the step states one.
    """
    slot = f"{step.id}_total"
    picked = step.picked.scope if step.picked is not None else None
    if picked is not None:
        state.used.add((step.id, "scope"))
    chosen = picked or "pooled"
    sides = sides_held(state, denominator)
    each = [sides.get(side, Held.ONE) for side in key_phrases(axis)]
    own = numerator != denominator and Held.ONE not in each
    if own or picked is not None:
        state.sites[slot] = Site("scope", (step.id,))
        state.decisions.append(
            default_decision(
                slot,
                description="What each share is a share of.",
                options=["pooled", "per_axis"],
                chosen=chosen,
                picked=picked,
                rationale="A share of the whole is a share of the total across every member.",
                fixes=[PICKED_FIXES["scope"]],
            )
        )
    add(
        state,
        step,
        {
            "kind": "share_of",
            "numerator": {"input_id": numerator},
            "denominator": {"input_id": denominator},
            "axis": axis,
            "denominator_scope": chosen,
            **({"decision_ids": [slot]} if own or picked is not None else {}),
            **(over or {}),
        },
    )


def scope_not_taken(state: Lowering, step: Step) -> None:
    """Mark `step` a share of one total, with a problem for a picked share denominator on it."""
    state.one_total.add(step.id)
    if step.picked is not None and step.picked.scope is not None:
        # Said here, so no `picked_not_used` problem says it again.
        state.used.add((step.id, "scope"))
        state.problems.append(
            Problem(step.id, "picked", "field_not_taken", "this share takes no picked scope")
        )


def open_upstream(state: Lowering, step: Step, side: str) -> bool:
    return any(side in state.across.get(read.id, ()) for read in state.reads_of(step.id))


def holds_rates(state: Lowering, requirement_id: str) -> bool:
    """Whether `requirement_id` has figures no sum over years keeps the unit of: a share's, a
    quotient's, or a read's published as a per cent or a rate.
    """
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None:
        return False
    match requirement["kind"]:
        case "share_of":
            return True
        case "dataset":
            reading = state.readings.readings.get(str(requirement.get("source_spec_id")))
            source = reading.source if reading is not None else None
            return (
                source is not None
                and source.unit_ref is not None
                and unit_reading(source.unit_ref, label=source.unit_label).kind
                in ("percent", "rate", "relative_change")
            )
        case "filter" | "aggregate":
            return holds_rates(state, requirement["input_id"])
    return _per_unit(state, requirement_id)


def _per_unit(state: Lowering, requirement_id: str) -> bool:
    """Whether `requirement_id` has a quotient's per-unit figures, kept through each step that keeps
    their unit. Must match `harness.plan.shapes.roles`' `composed_unit`.
    """
    requirement = next((r for r in state.requirements if r["id"] == requirement_id), None)
    if requirement is None:
        return False
    match requirement["kind"]:
        case "quotient_of":
            return True
        case "filter" | "aggregate":
            return _per_unit(state, requirement["input_id"])
        case "growth" if requirement.get("change") == "absolute":
            return _per_unit(state, requirement["input_id"])
        case "rank" if requirement.get("limit") is not None or not requirement.get("per_period"):
            return _per_unit(state, requirement["input_id"])
    return False


def lower_filter(state: Lowering, step: Step) -> None:
    assert step.of is not None
    predicates: list[dict[str, Any]] = []
    source = state.steps[step.of]
    countries = source.op is Op.READ and "country" in state.across.get(source.id, ())
    if countries:
        predicates.append(place_level())
    names: list[str] = []
    for item in step.keep:
        if (level := PLACE_LEVEL_WORDS.get(item.lower())) is not None and countries:
            # A filter over every country keeps countries already, on any side.
            if level != COUNTRY_LEVEL:
                state.problems.append(
                    Problem(
                        step.id,
                        "keep",
                        "level_not_held",
                        f"{step.of} reads countries only, so a filter of it keeps no "
                        f"{level}; drop {item!r} from keep",
                    )
                )
        elif level is not None:
            predicates.append(_kept_level(state, step.of, level))
        elif (match := THRESHOLD.match(item)) is not None:
            years, op, _ = match.groups()
            value = threshold_value(match)
            if years:
                predicates.append({"kind": "period_threshold", "op": VALUE_OPS[op], "year": value})
            else:
                predicates.append({"kind": "value_threshold", "op": VALUE_OPS[op], "value": value})
        else:
            names.append(item)
    open_side = _open_side_kept(state, step, names)
    if open_side is not None:
        members = _members_kept(state, step, names, open_side)
        predicates.append(
            {
                "kind": "member_in",
                "members": [
                    one for name in members for one in members_stated(state, name, open_side)
                ],
            }
        )
        names = [name for name in names if name not in members]
    if names:
        _members_unnamed(state, step, names)
        by = step.by if open_side is None else None
        role = by or _role_of(state, step.of, names[0])
        predicate: dict[str, Any] = {"kind": "entity_in", "names": names}
        if role is not None:
            predicate["role"] = role
        predicates.append(predicate)
    source_id = state.years.get(step.of, step.of)
    add(state, step, {"kind": "filter", "input_id": source_id, "predicates": predicates})
    _narrow_years(state, step.id, predicates)


def _narrow_years(state: Lowering, step_id: str, predicates: Sequence[Mapping[str, Any]]) -> None:
    years = [(p["op"], p["year"]) for p in predicates if p["kind"] == "period_threshold"]
    if not years:
        return
    state.counted.pop(step_id, None)
    firsts = [year + (op == "gt") for op, year in years if op in ("eq", "gte", "gt")]
    lasts = [year - (op == "lt") for op, year in years if op in ("eq", "lte", "lt")]
    if lasts:
        state.capped.add(step_id)
    if (span := state.periods.get(step_id)) is None:
        return
    start, end = max([span[0], *firsts]), min([span[1], *lasts])
    if start <= end:
        state.periods[step_id] = (start, end)
        if lasts:
            state.latest[step_id] = end


def _members_kept(state: Lowering, step: Step, names: Sequence[str], side: str) -> list[str]:
    """Those of `names` that are members of the open `side`."""
    assert step.of is not None
    if step.by is not None:
        return list(names)
    reads = state.reads_of(step.of)
    named = {party.name for read in reads for party in state.parties.get(read.id, ())}
    return [name for name in names if name not in named]


def _open_side_kept(state: Lowering, step: Step, names: Sequence[str]) -> str | None:
    """The side filter `step` keeps members of that no read names: the one its `by` names, else the
    lone one its input is on member by member. `None` where there is no such side or several, or
    where a name is a sector a reading lists, whose rows have the code's label and not its node.
    """
    assert step.of is not None
    held = sides_held(state, input_id(state, step.of))
    sides = [side for side, how in held.items() if how in (Held.OPEN, Held.KEPT)]
    if not names or step.by == SECTOR:
        return None
    if step.by is not None:
        side = _side_among(list(held), step.by)
        return side if side in sides else None
    reads = state.reads_of(step.of)
    sectors = {label.casefold() for read in reads for label in _sectors_listed(state, read)}
    if len(sides) != 1 or any(name.casefold() in sectors for name in names):
        return None
    return sides[0] if _members_kept(state, step, names, sides[0]) else None


def _members_unnamed(state: Lowering, step: Step, names: Sequence[str]) -> None:
    """An `unnamed_member` problem for a filter keeping names no read under it names, where its
    input has no one side they could be members of, which admission refuses.

    It has a fix only where the filter reads a read open by sector directly and every name is a
    sector its reading lists: that read totalled by sector, in the filter's place.
    """
    assert step.of is not None
    reads = state.reads_of(step.of)
    named = sorted({party.name for read in reads for party in state.parties.get(read.id, ())})
    unknown = [name for name in names if name not in named]
    if not unknown or any(read.id not in state.parties for read in reads):
        return
    by_sector = [read for read in reads if _breaks_down_by_sector(state, read)]
    listed = {label.casefold() for read in by_sector for label in _sectors_listed(state, read)}
    sectors = all(name.casefold() in listed for name in names)
    source = state.steps[step.of]
    fix: tuple[Mapping[str, Any], ...] = ()
    if sectors and source.op is Op.READ:
        fix, total = _by_sector_in_place(state, step, source)
        remedy = (
            f"a sector is no party a filter keeps: in {step.id}'s place, take {total}, "
            f"{source.id} totalled by sector, every sector kept"
        )
    elif sectors:
        remedy = (
            f"a sector is no party a filter keeps: leave {step.id} out, and total "
            f"{joined([read.id for read in by_sector], oxford=False)} by sector before the steps "
            "that read it, every sector kept"
        )
    else:
        remedy = _keep_them_where(state, step)
        if source.op is Op.READ and _adds_named_sectors(state, source):
            remedy += (
                "; a sector is no party: for one figure of the sectors together, leave "
                f"{step.id} out, as the reading adds up the sectors it names; for a figure for "
                "each, total by sector"
            )
        elif by_sector:
            remedy += (
                "; a sector is no party: for a figure for each, total by sector; for one figure "
                "of some, read a measure that names them"
            )
    state.problems.append(
        Problem(
            step.id,
            "keep",
            "unnamed_member",
            f"{step.id} keeps {joined(unknown, oxford=False)}, which no read under {step.of} names "
            f"(they name {joined(named, oxford=False) if named else 'no party'}); {remedy}",
            fix=fix,
        )
    )


def _keep_them_where(state: Lowering, step: Step) -> str:
    assert step.of is not None
    held = sides_held(state, input_id(state, step.of))
    sides = [side for side, how in held.items() if how in (Held.OPEN, Held.KEPT)]
    if step.by is None and len(sides) > 1:
        return f"say which side: set by to {' or '.join(sides)}"
    if step.by is None and sides:
        return f"if each is a {sides[0]}, set by to {sides[0]}"
    for read in state.reads_of(step.of):
        if opened := [side for side in state.across.get(read.id, ()) if side != SECTOR]:
            return (
                f"{read.id} holds each {' and each '.join(opened)}: keep them in a filter of "
                f"{read.id}, or total {read.id} by that side first"
            )
    return "name them in the who of a read of the same measure"


def _sectors_listed(state: Lowering, read: Step) -> tuple[str, ...]:
    reading = state.readings.readings.get(str(read.spec)) if read.spec is not None else None
    return reading.sectors if reading is not None else ()


def _by_sector_in_place(
    state: Lowering, step: Step, read: Step
) -> tuple[tuple[Mapping[str, Any], ...], str]:
    """The steps that replace filter `step` with `read` totalled by sector, and that total's id. The
    draft's own such total serves only where it comes before the filter, so before every step
    reading the filter.
    """
    plain = Step(id=read.id, op=Op.AGGREGATE, of=read.id, by=SECTOR)
    before = state.draft.steps[
        : next(i for i, s in enumerate(state.draft.steps) if s.id == step.id)
    ]
    held = next(
        (s for s in before if s.model_copy(update={"id": read.id, "ask": ()}) == plain), None
    )
    total = held or plain.model_copy(update={"id": free_id(state, f"{read.id}_by_sector")})
    total = total.model_copy(update={"ask": tuple(sorted({*total.ask, *step.ask}))})
    readers = [
        reader.model_copy(
            update={
                name: total.id
                for name in ("of", "with_", "per")
                if getattr(reader, name) == step.id
            }
        )
        for reader in state.consumers.get(step.id, ())
    ]
    fix = tuple(
        s.model_dump(mode="json", by_alias=True, exclude_defaults=True) for s in (total, *readers)
    )
    return fix, total.id


def _breaks_down_by_sector(state: Lowering, read: Step) -> bool:
    if SECTOR in read.across:
        return True
    reading = state.readings.readings.get(str(read.spec)) if read.spec is not None else None
    return reading is not None and reading.sector


def _adds_named_sectors(state: Lowering, read: Step) -> bool:
    """Whether the figures of `read` are the sum of several named sectors, which takes no filter."""
    if SECTOR in read.across or not _breaks_down_by_sector(state, read):
        return False
    source = state.readings.readings[str(read.spec)].source
    code_system = BREAKDOWN_CODE_SYSTEMS[BreakdownDimension.SECTOR]
    return source is not None and len(bound_codes(source, code_system)) > 1


def _kept_level(state: Lowering, step_id: str, level: str) -> dict[str, Any]:
    """A place level a draft's filter keeps. On a side the reads have open it refuses a place of
    unknown type.
    """
    sides = {side for read in state.reads_of(step_id) for side in state.across.get(read.id, ())}
    sides.discard("country")
    if len(sides) != 1:
        return {"kind": "place_level", "level": level}
    return {"kind": "place_level", "level": level, "role": sides.pop(), "strict": True}


def _role_of(state: Lowering, step_id: str, name: str) -> str | None:
    for read in state.reads_of(step_id):
        for party in state.parties.get(read.id, ()):
            if party.name == name:
                return party.role
    return None


def requirement_inputs(requirement: Mapping[str, Any]) -> list[str]:
    refs = [requirement.get("input_id"), requirement.get("left_id"), requirement.get("right_id")]
    sides = ("numerator", "denominator", "minuend", "subtrahend", "left", "right")
    refs += [
        requirement[side]["input_id"]
        for side in sides
        if isinstance(requirement.get(side), Mapping)
    ]
    return [ref for ref in refs if isinstance(ref, str)]
