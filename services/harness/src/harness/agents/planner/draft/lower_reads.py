"""Lowers draft readings to plan reads."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from common.reading.lists import joined

from harness.agents.planner.draft.lower_ops import (
    Lowering,
    add,
    derived_breakdown,
    free_id,
    keep_latest_years,
    latest_years,
    place_level,
)
from harness.agents.planner.draft.model import (
    COUNTRY_LEVEL,
    READING_FIELDS,
    SECTOR,
    STEP_DEFAULTS,
    YEARS,
    Op,
    Party,
    Problem,
    Reading,
    Step,
    Unit,
    inputs,
    year_of,
)
from harness.pipeline.evidence.matching import names_source

_SHARES = (Op.SHARE_OF, Op.SHARE_OF_TOTAL)


def lower_read(state: Lowering, step: Step) -> None:
    if step.spec is not None:
        _lower_pinned_read(state, step)
        return
    if step.from_ is None or step.to is None:
        state.problems.append(
            Problem(
                step.id, "from", "years_unknown", "state from and to for a read with no reading"
            )
        )
        return
    if not step.who and not [side for side in step.across if side != SECTOR]:
        # A dataset requirement names an entity or states its parties in `across`, and
        # sector is no party (`unpinned_read`).
        state.problems.append(
            Problem(
                step.id,
                "who",
                "field_missing",
                "a read of a measure names who it is about, or in across the sides it "
                "reads member by member",
            )
        )
        return
    start = state.year(step.from_, step, "from", latest=None)
    end = state.year(step.to, step, "to", latest=None)
    if start is None or end is None or step.measure is None:
        return
    body = unpinned_read(step, (start, end))
    sides = tuple(body.get("across", ()))
    _finish_read(state, step, body, parties=step.who, across=sides, span=(start, end))


def unpinned_read(step: Step, span: tuple[int, int]) -> dict[str, Any]:
    """The dataset requirement a read no reading serves lowers to over `span`, before
    any filter after it: its measure, parties, sides, series code, publisher and unit."""
    body: dict[str, Any] = {
        "kind": "dataset",
        "id": step.id,
        "measure": step.measure,
        "entities": [party(member) for member in step.who],
        "period": {"start": span[0], "end": span[1]},
    }
    # Sector is no party: read member by member, it is the read's breakdown.
    if sides := [side for side in step.across if side != SECTOR]:
        body["across"] = sides
    if step.code is not None:
        body["source_code"] = step.code
    if step.source is not None:
        body["source"] = step.source
    if step.unit is not None:
        body["unit"] = step.unit.model_dump(exclude_none=True)
    return body


def _lower_pinned_read(state: Lowering, step: Step) -> None:
    """A read of a reading: everything but its years, and those unless stated, from the reading."""
    stated = [name for name in READING_FIELDS if getattr(step, name) != STEP_DEFAULTS[name]]
    if stated:
        state.problems += _fields_not_taken(state, step, stated)
        return
    reading = state.readings.readings.get(str(step.spec))
    if reading is None:
        say = (
            f"{step.spec} is a candidate the user picks; ask them with ask_user, the "
            "part's candidates as its options"
            if step.spec in state.readings.candidates
            else "read a spec id the readings list"
        )
        state.problems.append(Problem(step.id, "spec", "unknown_spec", say))
        return
    window = reading.window or _stated_years(step)
    if window is None:
        # Search settled no years for the reading (`harness.pipeline.contracts.settled_window`),
        # such as a `latest` whose places hold different newest years: the read states its own.
        say = f"{step.spec} holds no settled years; state from and to as years"
        state.problems.append(Problem(step.id, "from", "window_unknown", say))
        return
    latest = window[1]
    start, end = window
    open_end = _runs_to_newest(step, reading)
    if step.from_ is not None:
        start = state.year(step.from_, step, "from", latest=latest)
    if step.to is not None:
        end = state.year(step.to, step, "to", latest=latest)
    if start is None or end is None:
        return
    last = counted_last(step, reading)
    if open_end:
        latest = state.newest.get(step.id, latest)
    if last is not None:
        start, end = latest - last + 1, latest
    body: dict[str, Any] = {
        "kind": "dataset",
        "measure": reading.text or step.spec,
        "entities": [party(member) for member in reading.parties],
        "period": {"start": start, "end": end},
    }
    if open_end:
        body["period_end_open"] = True
    if reading.across:
        body["across"] = list(reading.across)
    body["source_spec_id"] = step.spec
    # The unit the user chose prices for. Any other read states none, so pricing reads its
    # part in the part's one unit (`harness.turn.price_gate.price_plan_reads`).
    if (unit := state.readings.units.get(str(step.spec))) is not None:
        body["unit"] = dict(unit)
    if (option := _stated_option(state, step, reading)) is not None:
        body["scope_options"] = [option]
    _finish_read(
        state,
        step,
        body,
        parties=reading.parties,
        across=reading.across,
        span=(start, end),
        last=last,
    )
    state.latest[step.id] = latest
    if open_end:
        state.open_reads.add(step.id)


def _runs_to_newest(step: Step, reading: Reading) -> bool:
    """Whether a read of `reading` runs to the newest data: it counts its latest years, ends
    at `latest`, or states no end over a reading that has none."""
    if step.last is not None:
        return True
    return step.to == "latest" if step.to is not None else reading.open_end


def counted_last(step: Step, reading: Reading) -> int | None:
    """How many latest years a read of `reading` counts, or `None`: its `last`, or the one
    latest year where it runs from the newest on."""
    from_newest = step.from_ == "latest" and _runs_to_newest(step, reading)
    return step.last or (1 if from_newest else None)


def own_newest_years(state: Lowering) -> dict[str, int]:
    """The newest year of each read running to the newest data, whatever it is read beside."""
    newest: dict[str, int] = {}
    for step in state.draft.steps:
        reading = state.readings.readings.get(str(step.spec)) if step.spec is not None else None
        if step.op is Op.READ and reading is not None and _runs_to_newest(step, reading):
            window = reading.window or _stated_years(step)
            if window is not None:
                newest[step.id] = window[1]
    return newest


def newest_years(state: Lowering) -> dict[str, int]:
    """The newest year each read running to the newest data counts from. Reads one step
    rests on count from one year, the earliest of their newest, since a run finds one newest
    year for them all (`harness.plan.model.requirements.check_rolling_years_agree`); reads no
    step brings together each count from their own."""
    newest = own_newest_years(state)
    together = {read: {read} for read in newest}
    for step in state.draft.steps:
        reads = [read.id for read in state.reads_of(step.id) if read.id in newest]
        merged = set().union(*(together[read] for read in reads))
        for read in merged:
            together[read] = merged
    return {read: min(newest[other] for other in group) for read, group in together.items()}


def _stated_years(step: Step) -> tuple[int, int] | None:
    """The years a read states as whole years in both `from` and `to`, else `None`."""
    if step.from_ is None or step.to is None:
        return None
    start, end = year_of(step.from_, latest=None), year_of(step.to, latest=None)
    return (start, end) if start is not None and end is not None else None


def _fields_not_taken(state: Lowering, step: Step, stated: Sequence[str]) -> list[Problem]:
    """The problems of a read of a reading that states `stated`, which the reading
    fixes; the fix of each reads the reading as it stands, pinned. A field that says what
    the reading already holds is `field_not_taken`, whose fix the server applies alone
    (`harness.agents.planner.carried._settled_alone`), unless another field says otherwise.
    The model settles the others, since the fix would change what the user is shown:

    - `party_not_in_reading`: `who` names a party the reading does not. A filter keeps only
      the parties a read names (`_members_unnamed`), so the model adds a read naming them or
      declines the asks that need them.
    - `unit_not_in_reading`: a unit the plan would not read the reading in (`_reads_in`).
    - `split_not_in_reading`: a split by sector that no step over the read makes.
    - `measure_not_in_reading`, `code_not_in_reading` and `source_not_in_reading`: a value
      the reading does not confirm, by differing from it or by having nothing to compare."""
    fixed = step.model_copy(update={name: STEP_DEFAULTS[name] for name in stated})
    fix = (fixed.model_dump(mode="json", by_alias=True, exclude_defaults=True),)
    reading = state.readings.readings.get(str(step.spec))
    if reading is None:
        # An unknown spec is the read's problem once the fields are gone (`unknown_spec`).
        return [_same_as_reading(step, stated, fix)]
    problems: list[Problem] = []

    def told(name: str, say: str, *, what: str | None = None) -> None:
        problems.append(Problem(step.id, name, f"{what or name}_not_in_reading", say, fix=fix))

    own = [party.name for party in reading.parties]
    if names := [party.name for party in step.who if party.name not in own]:
        told(
            "who",
            f"{step.spec} names {joined(own, oxford=False) if own else 'no party'}, not "
            f"{joined(names, oxford=False)}; a read of a reading takes its parties from it: read it "
            f"without {joined(list(stated), oxford=False)}, and add a read naming "
            f"{joined(names, oxford=False)}, or decline the asks that need them",
            what="party",
        )
    if step.unit is not None and not _reads_in(state, step, step.unit):
        told(
            "unit",
            f"the plan reads {step.spec} in the prices the search or the user settled, and "
            "states no others: leave unit out, or, where an ask names other prices, read a "
            "reading in them or decline the ask",
        )
    if SECTOR in step.across and derived_breakdown(state, fixed) is None:
        told(
            "across",
            f"to split {step.id} by sector, total it in an aggregate by {SECTOR}; a read of a "
            "reading states no across",
            what="split",
        )
    for name in _unconfirmed(step, reading):
        told(
            name,
            f"{step.spec} does not confirm this {name}: leave {name} out if the reading is what "
            "the ask needs, else read the measure with no spec, or decline the ask",
        )
    return problems or [_same_as_reading(step, stated, fix)]


def _same_as_reading(
    step: Step, stated: Sequence[str], fix: tuple[Mapping[str, Any], ...]
) -> Problem:
    say = f"a read of a reading states no {', '.join(stated)}; the reading fixes them"
    return Problem(step.id, stated[0], "field_not_taken", say, fix=fix)


def _unconfirmed(step: Step, reading: Reading) -> list[str]:
    """Those of the measure, code and source `step` states that `reading` does not confirm:
    a measure under none of its names, a code its source is not exactly, and a source
    Search did not resolve to its own or name it by."""
    source = reading.source
    found: list[str] = []
    if step.measure is not None:
        names = [reading.spec_id, reading.text]
        if source is not None:
            names += [source.measure_label, source.concept_label, source.searched_as]
        if _plain(step.measure) not in {_plain(name) for name in names if name}:
            found.append("measure")
    if step.code is not None and (
        source is None or step.code.strip().upper() not in source.exact_codes
    ):
        found.append("code")
    if step.source is not None and (source is None or not names_source(source, step.source)):
        found.append("source")
    return found


def _plain(words: str) -> str:
    return " ".join(words.casefold().split())


def _reads_in(state: Lowering, step: Step, unit: Unit) -> bool:
    """Whether the plan reads `step`, a read of a reading, in `unit`: the unit the user chose
    for the reading, else the one a plan reads it in alone (`Readings.unit_read`), where every
    read a step combines it with is read in that unit too. Pricing can move reads that
    differ (`harness.turn.price_gate.price_plan_reads`), and constant prices differ where
    their words do, as donor prices do from recipient prices."""
    spec = str(step.spec)
    if (chosen := state.readings.units.get(spec)) is not None:
        return unit.model_dump(mode="json", exclude_none=True) == chosen
    beside = {
        read.spec
        for other in state.draft.steps
        if other.op is not Op.READ and len(reads := state.reads_of(other.id)) > 1 and step in reads
        for read in reads
    } | {spec}
    if any(str(each) in state.readings.units for each in beside):
        return False
    reads = [state.readings.unit_read(str(each)) for each in beside]
    if any(read is None or read.unit != unit for read in reads):
        return False
    words = {read.words for read in reads if read is not None}
    return len(reads) == 1 or unit.prices == "current" or (len(words) == 1 and None not in words)


def _stated_option(state: Lowering, step: Step, reading: Reading) -> str | None:
    """The provider option a pinned read declares: the one the user's words state,
    where the reading's provider choice offers it, other than unavailable or refused
    by Search for this pin. Words summing the bilateral and multilateral lines take the
    choice's option counting core contributions. A reading whose choice cannot count
    the stated option is a `stated_provider_dropped` problem naming those it offers;
    a reading with no provider choice declares none."""
    stated, choice = state.readings.stated, reading.providers
    if stated is None or choice is None:
        return None
    offered = [
        option
        for option in choice.options
        if option.available and (reading.spec_id, option.option_id) not in state.readings.uncompiled
    ]
    summing = [o for o in offered if stated.sums_providers and o.scope == "contributions"]
    named = summing or [o for o in offered if o.option_id == stated.option_id]
    if named:
        return named[0].option_id
    if stated.option_id == choice.active and not stated.sums_providers:
        return choice.active
    state.problems.append(
        Problem(
            step.id,
            "spec",
            "stated_provider_dropped",
            f"the user's words {stated.words!r} ask for {stated.option_id}, which this "
            "reading cannot count; read one that can, or decline the ask",
            fix=({"offered": [option.option_id for option in offered]},),
        )
    )
    return None


def _finish_read(
    state: Lowering,
    step: Step,
    body: dict[str, Any],
    *,
    parties: tuple[Party, ...],
    across: tuple[str, ...],
    span: tuple[int, int],
    last: int | None = None,
) -> None:
    """Add a lowered read: the sector breakdown a by-sector step over it needs, the
    filter keeping its `last` latest years, and the place-level filter after a read over
    every country."""
    if derived_breakdown(state, step) is not None:
        body["breakdown"] = {"dimension": SECTOR, "level": 0}
        body["stat_vars"] = "separate"
    state.parties[step.id], state.across[step.id] = parties, across
    add(state, step, body)
    state.periods[step.id] = span
    state.latest[step.id] = span[1]
    if last is not None:
        state.years[step.id] = keep_latest_years(state, step, step.id, last, latest=span[1])
    if "country" in across and not _country_filter_follows(state, step):
        countries = free_id(state, f"{step.id}_countries")
        add(
            state,
            step,
            {
                "kind": "filter",
                "input_id": state.years.get(step.id, step.id),
                "predicates": [place_level()],
            },
            id_=countries,
        )
        state.countries[step.id] = countries
        state.periods[countries] = span
        state.latest[countries] = span[1]
        if last is not None:
            state.counted[countries] = last


def _country_filter_follows(state: Lowering, read: Step) -> bool:
    """Whether the read's only reader is a filter, which takes the place level itself."""
    readers = state.consumers.get(read.id, [])
    return len(readers) == 1 and readers[0].op is Op.FILTER


def is_place_level(predicate: Mapping[str, Any]) -> bool:
    """Whether `predicate` is the place-level filter to countries lowering writes
    (`place_level`), as a stored plan states it, with its defaults filled in."""
    return (
        predicate.get("kind") == "place_level"
        and predicate.get("level") == COUNTRY_LEVEL
        and predicate.get("role") is None
        and not predicate.get("strict")
    )


def latest_years_kept(requirement: Mapping[str, Any]) -> int | None:
    """How many latest years `requirement` keeps where it is the filter lowering writes
    after a read of them (`latest_years`), as a stored plan states it too; else `None`."""
    predicates = requirement.get("predicates") or ()
    if requirement["kind"] != "filter" or len(predicates) != 2:
        return None
    first, newest = predicates
    offset = (first.get("rolling") or {}).get("offset")
    if first["kind"] != "period_threshold" or not isinstance(offset, int):
        return None
    written = latest_years(1 - offset, latest=first["year"] - offset)
    return 1 - offset if [first, newest] == written else None


def party(party: Party) -> dict[str, Any]:
    body: dict[str, Any] = {"name": party.name}
    if party.role is not None:
        body["role"] = party.role
    if party.members:
        body["members"] = True
    return body


def collapses_years(state: Lowering, step: Step) -> bool:
    """Whether an aggregate puts its years to one figure: stated with `over='years'`, or
    the nearest aggregate to asks that are all marked across years, unless it keeps
    them for a change (`keeps_years`)."""
    if step.over == YEARS:
        return True
    return _nearest_to_marked(state, step) and not keeps_years(state, step)


def keeps_years(state: Lowering, step: Step) -> bool:
    """Whether the nearest aggregate to asks all marked across years keeps its years for
    a change after it, which compares two of them. It keeps none where another step
    after it answers an ask with no change between, since that ask would get a figure per
    year; where it totals a share, since yearly shares add up to no share; nor where a
    share reads its average or peak, which is no whole or part of one."""
    return (
        step.over != YEARS
        and _nearest_to_marked(state, step)
        and feeds(state, step, Op.CHANGE_OVER)
        and not _answered_beside_change(state, step)
        and not _rests_on_share(state, step)
        and not (step.how in ("mean", "max") and feeds(state, step, *_SHARES))
    )


def _nearest_to_marked(state: Lowering, step: Step) -> bool:
    """Whether every ask `step` answers or feeds is marked across years, with no step
    after it that reduces rows itself: an aggregate, or a ranking, which sums each
    entity's years first."""
    return state.marked(state.asks_reached(step)) and not feeds(state, step, Op.AGGREGATE, Op.TOP_N)


def feeds(state: Lowering, step: Step, *ops: Op) -> bool:
    """Whether a step of one of `ops` reads the result of `step`, directly or through
    other steps."""
    return any(
        consumer.op in ops or feeds(state, consumer, *ops)
        for consumer in state.consumers.get(step.id, ())
    )


def change_asks(state: Lowering, step: Step) -> set[int]:
    """The asks answered by a change that reads the result of `step`, directly or
    through other steps, or by a step after that change."""
    asks: set[int] = set()
    for consumer in state.consumers.get(step.id, ()):
        if consumer.op is Op.CHANGE_OVER:
            asks |= state.asks_reached(consumer)
        else:
            asks |= change_asks(state, consumer)
    return asks


def _rests_on_share(state: Lowering, step: Step) -> bool:
    """Whether the result of `step` is computed from a share's."""
    return any(
        state.steps[ref].op in _SHARES or _rests_on_share(state, state.steps[ref])
        for ref in inputs(step)
    )


def _answered_beside_change(state: Lowering, step: Step) -> bool:
    """Whether a step after `step` answers an ask with no change between the two."""
    return any(
        bool(consumer.ask) or _answered_beside_change(state, consumer)
        for consumer in state.consumers.get(step.id, ())
        if consumer.op is not Op.CHANGE_OVER
    )
