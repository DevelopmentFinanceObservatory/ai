"""Lowers draft readings to plan reads."""

from __future__ import annotations

import logging
from collections.abc import Container, Iterable, Mapping, Sequence
from typing import Any

from common.reading.lists import joined

from harness.agents.planner.draft.lower_ops import (
    Lowering,
    add,
    derived_breakdown,
    feeds,
    free_id,
    input_id,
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
from harness.plan.terms.parties import COUNTRY
from harness.turn.price_gate import DraftedRead
from harness.wire.units import UnitChoice

logger = logging.getLogger(__name__)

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
    any filter after it: its measure, parties, sides, series code, publisher and unit. A
    unit the model chose is only the one to search in, and the plan settles the prices
    (`harness.turn.price_gate.price_plan_reads`)."""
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
        name = "search_unit" if step.unit.model_chosen else "unit"
        body[name] = step.unit.model_dump(exclude_none=True, exclude={"model_chosen"})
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
    open_end = runs_to_newest(step, reading)
    if step.from_ is not None:
        start = state.year(step.from_, step, "from", latest=latest)
    if step.to is not None:
        end = state.year(step.to, step, "to", latest=latest)
    if start is None or end is None:
        return
    if start > end:
        say = f"the read ends in {end}, before it starts in {start}; state from and to as years"
        state.problems.append(Problem(step.id, "from", "bad_year", say))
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
    elif reading.latest_year and step.from_ is None and step.to is None:
        body["period_latest"] = True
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
    # A step over a read that names its last year counts from that year.
    state.latest[step.id] = latest if open_end else end
    if open_end:
        state.open_reads.add(step.id)


def runs_to_newest(step: Step, reading: Reading) -> bool:
    """Whether a read of `reading` runs to the newest data: it counts its latest years, ends
    at `latest`, or states no end over a reading that has none."""
    if step.last is not None:
        return True
    return step.to == "latest" if step.to is not None else reading.open_end


def counted_last(step: Step, reading: Reading) -> int | None:
    """How many latest years a read of `reading` counts, or `None`: its `last`, or the one
    latest year where it runs from the newest on."""
    from_newest = step.from_ == "latest" and runs_to_newest(step, reading)
    return step.last or (1 if from_newest else None)


def named_years(step: Step, reading: Reading | None) -> tuple[int, int] | None:
    """The first and last years a read covers by name; `None` where it runs to the newest data
    or its years are unknown."""
    if reading is None:
        return _stated_years(step)
    return None if runs_to_newest(step, reading) else _years(step, reading)


def own_newest_years(state: Lowering) -> dict[str, int]:
    """The newest year of each read running to the newest data, whatever it is read beside."""
    newest: dict[str, int] = {}
    for step in state.draft.steps:
        reading = state.readings.readings.get(str(step.spec)) if step.spec is not None else None
        if step.op is Op.READ and reading is not None and runs_to_newest(step, reading):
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

    - `party_not_in_reading`: `who` names a party the reading does not. Where the reading holds
      their side member by member, a filter of the read keeps them, else the model adds a read
      naming them or declines the asks that need them.
    - `unit_not_in_reading`: a unit the plan would not read the reading in (`_reads_in`).
    - `split_not_in_reading`: a split by sector that no step over the read makes.
    - `measure_not_in_reading`, `code_not_in_reading`, `source_not_in_reading`, and a side or a
      role under the codes above: a value that says something else than the reading
      (`_contradicted`). One nothing known matches is settled with the rest, and logged."""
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
        missing = joined(names, oxford=False)
        sides = {party.role or COUNTRY for party in step.who if party.name in names}
        remedy = (
            f"keep {missing} in a filter of {step.id}, which holds each {next(iter(sides))}"
            if len(sides) == 1 and sides <= set(reading.across)
            else f"add a read naming {missing}, or decline the asks that need them"
        )
        told(
            "who",
            f"{step.spec} names {joined(own, oxford=False) if own else 'no party'}, not "
            f"{missing}; a read of a reading takes its parties from it: read it "
            f"without {joined(list(stated), oxford=False)}, and {remedy}",
            what="party",
        )
    if step.unit is not None and not _reads_in(state, step, step.unit):
        told(
            "unit",
            f"the plan settles the prices of {step.spec} from the user's choice, the "
            "conversation and the years it reads: leave unit out, or, where an ask names other "
            "prices, read a reading in them or decline the ask",
        )
    if SECTOR in step.across and derived_breakdown(state, fixed) is None:
        told(
            "across",
            f"to split {step.id} by sector, total it in an aggregate by {SECTOR}; a read of a "
            "reading states no across",
            what="split",
        )
    seen = {each.field for each in problems}
    for name, what in _contradicted(state, step, reading).items():
        if name not in seen:
            told(
                name,
                f"{step.spec} holds another {name} than this read states: leave {name} out if "
                "the reading is what the ask needs, else read another reading, read the measure "
                "with no spec, or decline the ask",
                what=what,
            )
    if not problems:
        logger.info("a read of %s takes its %s from the reading", step.spec, ", ".join(stated))
        problems.append(_same_as_reading(step, stated, fix))
    return problems


def _same_as_reading(
    step: Step, stated: Sequence[str], fix: tuple[Mapping[str, Any], ...]
) -> Problem:
    say = f"a read of a reading states no {', '.join(stated)}; the reading fixes them"
    return Problem(step.id, stated[0], "field_not_taken", say, fix=fix)


def _contradicted(state: Lowering, step: Step, reading: Reading) -> dict[str, str]:
    """Those of the measure, code, source, sides and roles `step` states that say something
    else than `reading`, each with the problem's code. A value contradicts where another
    reading of the conversation is known by it or open on it, where the dataset's own exact
    code differs, or where the reading holds a party in another role. One nothing
    known matches does not: "World Bank" says no other thing than "World Development
    Indicators"."""
    source = reading.source
    others = [
        other for other in state.readings.readings.values() if other.spec_id != reading.spec_id
    ]
    found: dict[str, str] = {}
    if step.measure is not None:
        stated = _plain(step.measure)
        if stated not in _measures(reading) and any(stated in _measures(o) for o in others):
            found["measure"] = "measure"
    if step.code is not None:
        code = step.code.strip().upper()
        own = _codes(reading)
        if code not in own and (own or any(code in _codes(other) for other in others)):
            found["code"] = "code"
    if step.source is not None and not (source is not None and names_source(source, step.source)):
        stated = _plain(step.source)
        if any(stated in _publishers(other) for other in others):
            found["source"] = "source"
    if any(
        side != SECTOR
        and side not in reading.across
        and any(side in other.across for other in others)
        for side in step.across
    ):
        found["across"] = "split"
    roles = {party.name: party.role for party in reading.parties if party.role is not None}
    if any(
        party.role is not None
        and party.name in roles
        and _SIDES.get(party.role, party.role) != _SIDES.get(str(roles[party.name]))
        for party in step.who
    ):
        found["who"] = "party"
    return found


# A debt's sides as the sides of aid, whose word a read may state for either.
_SIDES = {"donor": "donor", "creditor": "donor", "recipient": "recipient", "debtor": "recipient"}


def _measures(reading: Reading) -> set[str]:
    """The names `reading`'s measure goes by."""
    names = [reading.spec_id, reading.text]
    if (source := reading.source) is not None:
        names += [source.measure_label, source.concept_label, source.searched_as]
    return {_plain(name) for name in names if name}


def _codes(reading: Reading) -> set[str]:
    return {code.upper() for code in reading.source.exact_codes} if reading.source else set()


def _publishers(reading: Reading) -> set[str]:
    """The names `reading`'s source goes by."""
    if (source := reading.source) is None:
        return set()
    return {_plain(name) for name in (source.provenance_ref, source.provenance_label) if name}


def _plain(words: str) -> str:
    return " ".join(words.casefold().split())


def _reads_in(state: Lowering, step: Step, unit: Unit) -> bool:
    """Whether the plan is sure to read `step`, a read of a reading, in `unit`: pricing's own
    rule over the readings the draft reads (`Readings.plan_units`) settles it so. A unit in
    constant prices with no base year is any in its currency. So is any on a read that only
    shares are worked out from, less those of a change over time, since such a read is in
    current prices whatever it states. Reads a step combines with it are in one unit where
    their words agree too, since constant prices differ where their words
    do, as donor prices do from recipient prices. A read of a measure with no reading may bring
    constant prices in, where it states another unit or covers several years."""
    drafted = [each for each in state.draft.steps if each.op is Op.READ]
    pinned = {each.id: each for each in drafted if each.spec is not None}
    combined = _combined(state)
    settled = state.readings.plan_units(_drafted(state, pinned.values()), combined, _tabled(state))
    if (own := settled.get(step.id)) is None:
        return False
    held = own[0]
    if _only_for_shares(state, step, settled):
        return unit.currency == held.currency
    if (unit.currency, unit.prices) != (held.currency, held.prices.value) or unit.base_year not in (
        None,
        held.base_year,
    ):
        return False
    constant = unit.prices == "constant"
    if any(
        not (each.unit in (None, unit) or each.unit.model_chosen)
        or not (constant or _one_year(each))
        for each in drafted
        if each.id not in pinned
    ):
        return False
    beside = {read for group in combined if step.id in group for read in group}
    words = {settled[read][1] if read in settled else None for read in beside | {step.id}}
    return not constant or len(beside) < 2 or (len(words) == 1 and None not in words)


def _shares_money(state: Lowering, step: Step, money: Container[str]) -> bool:
    """Whether `step` is a share, or a ratio of two of the amounts `money`, which follows the
    rule of a share (`harness.turn.price_gate.price_plan_reads`)."""
    if step.op not in _SHARES or step.how != "ratio":
        return step.op in _SHARES
    if step.of is None or step.per is None:
        return False
    top, bottom = (
        {read.spec for read in state.reads_of(side) if read.id in money}
        for side in (step.of, step.per)
    )
    return bool(top and bottom) and top != bottom


def divides_money(state: Lowering, step: Step) -> bool:
    """Whether `step` is a share, or a ratio of two amounts of money (`_shares_money`)."""
    if step.op not in _SHARES or step.how != "ratio":
        return step.op in _SHARES
    pinned = [each for each in state.draft.steps if each.op is Op.READ and each.spec is not None]
    money = state.readings.plan_units(_drafted(state, pinned), _combined(state), _tabled(state))
    return _shares_money(state, step, money)


def rests_on_yearly_share(state: Lowering, step: Step) -> bool:
    """Whether the result of `step` is a share or a ratio of money (`divides_money`), or is
    computed from one, over several years. Added over its years it is no share of them."""
    span = state.periods.get(input_id(state, step.id)) or state.periods.get(step.id)
    if span is None or span[0] == span[1]:
        return False
    return divides_money(state, step) or any(
        rests_on_yearly_share(state, state.steps[ref]) for ref in inputs(step)
    )


def _over_change(state: Lowering, step: Step) -> bool:
    """Whether the result of `step` is computed from a change over time, whose prices a share
    then takes (`harness.plan.model.requirements.divides_change`)."""
    return any(
        state.steps[ref].op is Op.CHANGE_OVER or _over_change(state, state.steps[ref])
        for ref in inputs(step)
    )


def _only_for_shares(state: Lowering, step: Step, money: Container[str]) -> bool:
    """Whether nothing but shares of the amounts `money` (`_shares_money`) reads `step`, none of
    them of a change (`_over_change`), and no ask is answered with it."""
    shares = {
        each.id
        for each in state.draft.steps
        if _shares_money(state, each, money) and not _over_change(state, each)
    }
    pending = [step]
    seen: set[str] = set()
    while pending:
        read = pending.pop()
        if read.id in seen:
            continue
        seen.add(read.id)
        readers = [
            each for each in state.draft.steps if read.id in inputs(each) and each.id not in shares
        ]
        shared = any(read.id in inputs(each) for each in state.draft.steps if each.id in shares)
        if read.ask or not (readers or shared):
            return False
        pending += readers
    return True


def _drafted(state: Lowering, steps: Iterable[Step]) -> list[DraftedRead]:
    """`steps`, reads of readings, as pricing reads them."""
    reads: list[DraftedRead] = []
    for step in steps:
        spec = str(step.spec)
        reading = state.readings.readings.get(spec)
        if reading is None or reading.source is None:
            continue
        picked = state.readings.units.get(spec)
        reads.append(
            DraftedRead(
                step.id,
                spec,
                reading.source,
                _years(step, reading),
                UnitChoice.model_validate(picked) if picked is not None else None,
            )
        )
    return reads


def _combined(state: Lowering) -> list[frozenset[str]]:
    """The reads each comparison, and each share of a change over time, of the draft holds to one
    unit, as the plan's operations do (`harness.pipeline.compilation.unit_pairs`). The amounts of
    any other share are in current prices, apart from the plan's other money."""
    return [
        frozenset(read.id for side in inputs(step) for read in state.reads_of(side))
        for step in state.draft.steps
        if step.op is Op.COMPARE or (step.op in _SHARES and _over_change(state, step))
    ]


def _tabled(state: Lowering) -> list[frozenset[str]]:
    """The reads each join of the draft sets side by side, those under a share or a change left
    out, whose figures are in no prices of their own."""

    def shown(ref: str) -> set[str]:
        step = state.steps[ref]
        if step.op is Op.READ:
            return {ref}
        if step.op in (*_SHARES, Op.CHANGE_OVER):
            return set()
        return {read for each in inputs(step) for read in shown(each)}

    return [
        frozenset(shown(step.of) | shown(step.with_))
        for step in state.draft.steps
        if step.op is Op.JOIN and step.of is not None and step.with_ is not None
    ]


def _years(step: Step, reading: Reading) -> tuple[int, int] | None:
    """The first and last years a read of `reading` covers, where known."""
    window = reading.window or _stated_years(step)
    if window is None:
        return None
    if (last := counted_last(step, reading)) is not None:
        return window[1] - last + 1, window[1]
    start = year_of(step.from_, latest=window[1]) if step.from_ is not None else window[0]
    end = year_of(step.to, latest=window[1]) if step.to is not None else window[1]
    return (start, end) if start is not None and end is not None else None


def _one_year(step: Step) -> bool:
    """Whether `step`, a read of a measure, covers one year."""
    return step.last is None and step.from_ is not None and step.from_ == step.to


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
    a change after it, which compares two of them (`_years_compared`). It keeps none where
    another step after it answers an ask with no change between, since that ask would get a
    figure per year; such a step reads a total over the years beside it where it can
    (`reads_total_beside`)."""
    return _years_compared(state, step) and not _answered_beside_change(state, step)


def reads_total_beside(state: Lowering, step: Step) -> list[Step]:
    """The steps that read aggregate `step` over all its years while a change reads it per
    year (`_years_compared`): where a step after it answers an ask with no change between,
    each step reading it that no change follows. Empty where one step both answers such an
    ask and feeds the change, since it needs one figure and the years at once."""
    if not (_years_compared(state, step) and _answered_beside_change(state, step)):
        return []
    beside: list[Step] = []
    for consumer in state.consumers.get(step.id, ()):
        if consumer.op is Op.CHANGE_OVER:
            continue
        if not feeds(state, consumer, Op.CHANGE_OVER):
            beside.append(consumer)
        elif consumer.ask or _answered_beside_change(state, consumer):
            return []
    return beside


def _years_compared(state: Lowering, step: Step) -> bool:
    """Whether a change after aggregate `step`, the nearest to asks all marked across years,
    can compare its years. It cannot where the aggregate totals a share, since yearly shares
    add up to no share, nor where a share reads its average or peak, which is no whole or
    part of one."""
    return (
        step.over != YEARS
        and _nearest_to_marked(state, step)
        and feeds(state, step, Op.CHANGE_OVER)
        and not _rests_on_share(state, step)
        and not (step.how in ("mean", "max", "min") and feeds(state, step, *_SHARES))
    )


def _nearest_to_marked(state: Lowering, step: Step) -> bool:
    """Whether every ask `step` answers or feeds is marked across years, with no step
    after it that reduces rows itself: an aggregate, or a ranking, which sums each
    entity's years first."""
    return state.marked(state.asks_reached(step)) and not feeds(state, step, Op.AGGREGATE, Op.TOP_N)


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
    return any(reader.ask for reader in read_before_change(state, step))


def read_before_change(state: Lowering, step: Step) -> list[Step]:
    """The steps that read the result of `step`, directly or through other steps, with
    no change between: those its years still reach, since a change puts them to one
    figure."""
    found: list[Step] = []
    for consumer in state.consumers.get(step.id, ()):
        if consumer.op is not Op.CHANGE_OVER:
            found += [consumer, *read_before_change(state, consumer)]
    return found
