"""Convention alternatives: the payloads a key figure's other readings are computed
from, derived from a task's reference payload and the reads its reference run made.

A task open on k convention axes gets every non-empty combination of flips, each
under a label starting "convention" (`expected_labels`), so each figure carries at
most 2^k values. Each axis has one other reading:

- price flips the task. Every money read goes to the basis the reference is off,
  constant at the one unit `harness.unit_offer.constant_unit` gives over all the
  task's money blocks, stated as the requirement's `unit` where the block converts
  USD both ways, else by re-pinning to the block's sibling in the other prices.
  Decisions fixing the unit go, with their ids. Reads in no currency stay.
- flow switches basis first: gross to net, net to gross, grant equivalent to net.
  A read whose basis is not open switches provider, bilateral to inclusive or back.
  The reading left out is named for the human read. The switched pin is compiled by
  the caller (`evals/x1_host/conventions.py`) and handed in as `Compiled`.
- years follows the task's reading (`YEAR_READINGS`). With A the last period of the
  reference's answered tables and N the newest period dev holds for the task's
  reads (`newest_period` from their blocks, else `probe_newest` from one run of
  `probe_payload` asking for A + 1): `latest` ends every end below N at N, a single-year rank's start too, and
  moves each year decision to the option naming N; `past` moves its window to end
  at N; `since` moves every start equal to the earliest one, Y, to Y+1, and the
  since task also flips its end as `latest` does. Where N is not past A there is no
  end flip.

`owned_faults` checks an alternative before it runs: it differs from the
reference only in the fields its label's axes own. `run_faults` checks it after:
the reads hold the intended unit and options and nothing else moved, the figures
sit in the same places (`figure_shape`), and an end flip reaches N.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from harness.scope_choices import PartScope
from harness.unit_offer import alternatives as unit_siblings
from harness.unit_offer import constant_unit, definition_unit, unit_offer
from pydantic import ValidationError
from submission.prices_choice import source_measure_key, source_unit

from x1host import key_figures

PREFIX = "convention"
MAX_VALUES = 4
PRICE, FLOW, YEARS = "price", "flow", "years"
# The since task's two year flips, which combine.
SINCE, END = "years-since", "years-end"
_CURRENCY = "USD"
_SPEC_PREFIX = "spec_"


class YearKind(StrEnum):
    """How a task's words read the years: the latest the data holds, the past n
    years, or the years since one."""

    LATEST = "latest"
    PAST = "past"
    SINCE = "since"


# Each years-open task's reading of its words. The test holds its keys to the
# `years` tasks of `cases/sets.json`.
YEAR_READINGS: dict[str, YearKind] = {
    "aggregate-cumulative-debt-flows-china-kenya": YearKind.PAST,
    "aggregate-total-education-oda-kenya-all-providers": YearKind.LATEST,
    "aggregate-total-education-oda-kenya-coverage-brief": YearKind.LATEST,
    "quotient-external-debt-gdp-kenya-nigeria": YearKind.LATEST,
    "quotient-gdp-per-person-guatemala": YearKind.LATEST,
    "rank-top-donors-guatemala-since-2020": YearKind.SINCE,
    "rank-top-donors-guatemala": YearKind.LATEST,
    "rank-top-donors-malawi-latest-year-and-series": YearKind.LATEST,
    "rank-top-donors-malawi": YearKind.LATEST,
    "sum-bilateral-plus-imputed-france-guatemala": YearKind.LATEST,
}

# The requirement fields each axis owns, and the decision fixes.
_REQUIREMENT_OWNERS = {
    "unit": PRICE,
    "scope_options": FLOW,
    "period": YEARS,
    "period_end_open": YEARS,
    "window_start": YEARS,
    "window_end": YEARS,
}
_UNIT_FIXES = frozenset({"unit", "prices"})
_YEAR_FIXES = frozenset({"period", "window_start", "window_end"})
# The other reading of each basis and provider option; one absent has none.
_BASIS_FLIP = {
    "measure_basis:gross": "measure_basis:net",
    "measure_basis:net": "measure_basis:gross",
    "measure_basis:grant_equivalent": "measure_basis:net",
}
_PROVIDER_FLIP = {
    "provider:bilateral": "provider:inclusive",
    "provider:inclusive": "provider:bilateral",
}


class NoAlternativeError(ValueError):
    """The label has no alternative for this task; the message says why."""


# --- labels --------------------------------------------------------------------------


def flips_of(task_id: str, axes: Sequence[str]) -> list[str]:
    """The flips a task open on `axes` combines: price, flow and years in the order
    `axes` lists them, the since task's years as its two flips."""
    flips: list[str] = []
    for axis in axes:
        if axis == YEARS and YEAR_READINGS.get(task_id) is YearKind.SINCE:
            flips += [SINCE, END]
        else:
            flips.append(axis)
    return flips


def label_of(flips: Iterable[str]) -> str:
    return f"{PREFIX} {'+'.join(flips)}"


def flips_in(label: str) -> tuple[str, ...]:
    return tuple(label.removeprefix(f"{PREFIX} ").split("+"))


def expected_labels(task_id: str, axes: Sequence[str]) -> list[str]:
    """Every non-empty combination of the task's flips, as labels: 2^k - 1.

    Raises:
        ValueError: The combinations would give a figure more than `MAX_VALUES`.
    """
    flips = flips_of(task_id, axes)
    if 2 ** len(flips) > MAX_VALUES:
        raise ValueError(f"{task_id}: {flips} give more than {MAX_VALUES} values")
    return [
        label_of(combo)
        for size in range(1, len(flips) + 1)
        for combo in itertools.combinations(flips, size)
    ]


def _axis(flip: str) -> str:
    return YEARS if flip in (SINCE, END) else flip


# --- reads ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Read:
    """What one dataset requirement read on a run: its spec id and block, the unit
    its source states, its measure key (`submission.prices_choice`), and its scope:
    the base spec id and the active option on each axis."""

    requirement: str
    spec_id: str
    block: Mapping[str, Any]
    currency: str | None = None
    prices: str | None = None
    base_year: int | None = None
    measure_key: str | None = None
    base_spec_id: str | None = None
    options: Mapping[str, str] = field(default_factory=dict)


def scope_of(block: Mapping[str, Any] | None) -> PartScope | None:
    raw = ((block or {}).get("resolved") or {}).get("scope_choices")
    if raw is None:
        return None
    try:
        return PartScope.from_search(raw)
    except ValidationError:
        return None


def read_of(requirement: str, source: Any, block: Mapping[str, Any]) -> Read:
    """`requirement`'s read from its workflow source (`planner.workflow.SelectedSource`)
    and the spec block it was read from."""
    unit = source_unit(source)
    scope = scope_of(block)
    return Read(
        requirement=requirement,
        spec_id=source.spec_id,
        block=block,
        currency=unit.currency,
        prices=None if unit.prices is None else str(unit.prices),
        base_year=unit.base_year,
        measure_key=source_measure_key(source),
        base_spec_id=None if scope is None else scope.base.spec_id,
        options={} if scope is None else {c.axis: c.active for c in scope.choices},
    )


# --- payload edits -------------------------------------------------------------------


@dataclass(frozen=True)
class Op:
    """A pin edit an axis made: a swap of spec id `old` for `new` wherever the payload
    names it, or, with `requirement`, a pin set on a requirement that had none."""

    axis: str
    new: str
    old: str | None = None
    requirement: str | None = None


def _hex(spec_id: str) -> str:
    return spec_id.removeprefix(_SPEC_PREFIX)


def _apply(payload: Mapping[str, Any], op: Op) -> dict[str, Any]:
    if op.old is not None:
        return json.loads(json.dumps(payload).replace(_hex(op.old), _hex(op.new)))
    body = json.loads(json.dumps(payload))
    for requirement in body["evidence_requirements"]:
        if requirement["id"] == op.requirement:
            requirement["source_spec_id"] = op.new
    return body


def _undo(payload: Mapping[str, Any], op: Op) -> dict[str, Any]:
    if op.old is not None:
        return json.loads(json.dumps(payload).replace(_hex(op.new), _hex(op.old)))
    body = json.loads(json.dumps(payload))
    for requirement in body["evidence_requirements"]:
        if requirement["id"] == op.requirement:
            requirement.pop("source_spec_id", None)
    return body


def _repin(payload: dict[str, Any], read: Read, new: str, axis: str) -> tuple[dict[str, Any], Op]:
    requirement = _requirement(payload, read.requirement)
    old = requirement.get("source_spec_id")
    op = Op(axis, new, old=old) if old else Op(axis, new, requirement=read.requirement)
    return _apply(payload, op), op


def _requirement(payload: Mapping[str, Any], requirement_id: str) -> dict[str, Any]:
    return next(r for r in payload["evidence_requirements"] if r["id"] == requirement_id)


def _drop_decisions(payload: dict[str, Any], fixes: Collection[str]) -> None:
    """Remove each decision fixing any of `fixes`, and its id wherever cited."""
    dropped = {
        d["slot"] for d in payload.get("decisions") or () if set(d.get("fixes") or ()) & set(fixes)
    }
    if not dropped:
        return
    payload["decisions"] = [d for d in payload["decisions"] if d["slot"] not in dropped]
    for requirement in payload["evidence_requirements"]:
        if "decision_ids" in requirement:
            kept = [i for i in requirement["decision_ids"] if i not in dropped]
            if kept:
                requirement["decision_ids"] = kept
            else:
                del requirement["decision_ids"]


# --- price ---------------------------------------------------------------------------


def _converts_both_ways(block: Mapping[str, Any]) -> bool:
    offer = unit_offer([block])
    return offer is not None and any(
        c.code == _CURRENCY and len(c.prices) == 2 for c in offer.currencies
    )


def _sibling(block: Mapping[str, Any], prices: str) -> tuple[str, int | None] | None:
    """The spec id and base year of `block`'s sibling in `prices` USD."""
    for spec_id, definition in unit_siblings(block).items():
        unit = definition_unit(definition)
        if unit is not None and unit.currency == _CURRENCY and str(unit.prices) == prices:
            return spec_id, unit.base_year
    return None


def price_flip(
    payload: Mapping[str, Any], reads: Sequence[Read]
) -> tuple[dict[str, Any], list[Op], dict[str, Any]]:
    """`payload` with every money read on the other basis, the pin edits made, and
    the unit the reads should now hold.

    Raises:
        NoAlternativeError: No money read, mixed bases, a read offering no other
            prices, or no one base year.
    """
    money = [read for read in reads if read.currency is not None]
    if not money:
        raise NoAlternativeError("no read is in a currency")
    bases = {read.prices for read in money}
    if len(bases) != 1 or None in bases:
        raise NoAlternativeError(f"the money reads hold prices {sorted(map(str, bases))}")
    target = "current" if bases == {"constant"} else "constant"
    by_unit = [read for read in money if _converts_both_ways(read.block)]
    by_sibling = {
        read.requirement: sibling
        for read in money
        if read not in by_unit and (sibling := _sibling(read.block, target)) is not None
    }
    if stuck := [
        r.requirement for r in money if r not in by_unit and r.requirement not in by_sibling
    ]:
        raise NoAlternativeError(f"{stuck} offer no {target} prices")
    if target == "current":
        unit: dict[str, Any] = {"currency": _CURRENCY, "prices": "current"}
    else:
        years = {year for _, year in by_sibling.values()}
        if by_unit:
            choice = constant_unit([read.block for read in by_unit], currency=_CURRENCY)
            if choice is None:
                raise NoAlternativeError("the money blocks share no constant base year")
            years.add(choice.base_year)
        if len(years) != 1 or None in years:
            raise NoAlternativeError(f"the money reads give base years {sorted(map(str, years))}")
        unit = {"currency": _CURRENCY, "prices": "constant", "base_year": years.pop()}
    body = json.loads(json.dumps(payload))
    _drop_decisions(body, _UNIT_FIXES)
    ops: list[Op] = []
    for read in money:
        if read in by_unit:
            _requirement(body, read.requirement)["unit"] = dict(unit)
            continue
        _requirement(body, read.requirement).pop("unit", None)
        body, op = _repin(body, read, by_sibling[read.requirement][0], PRICE)
        ops.append(op)
    return body, ops, unit


# --- flow ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Switch:
    """The flow switch of one read: the axis, the option it moves to, and the other
    reading left out, for the human read."""

    requirement: str
    spec_id: str
    axis: str
    option: str
    left_out: str | None = None


@dataclass(frozen=True)
class Compiled:
    """A switched pin as Search compiled it: its spec id, block, and the
    `planner.plan.AlignedPin` (as JSON) the entry must hold."""

    spec_id: str
    block: Mapping[str, Any]
    aligned: Mapping[str, Any] | None = None


def flow_switch(read: Read) -> Switch | None:
    """`read`'s flow switch; `None` for a read with no open basis or provider choice.

    Raises:
        NoAlternativeError: The open choice holds an option with no other reading.
    """
    scope = scope_of(read.block)
    if scope is None:
        return None
    open_axes = {c.axis: c for c in scope.choices if c.provenance != "explicit"}
    basis, provider = open_axes.get("measure_basis"), open_axes.get("provider")
    choice, flips = (basis, _BASIS_FLIP) if basis is not None else (provider, _PROVIDER_FLIP)
    if choice is None:
        return None
    option = flips.get(choice.active)
    offered = {o.option_id for o in choice.options if o.availability.status != "unavailable"}
    if option is None or option not in offered:
        raise NoAlternativeError(f"{read.requirement}: {choice.active} has no other reading")
    left_out = []
    if choice is basis and choice.active == "measure_basis:grant_equivalent":
        left_out.append("measure_basis:gross")
    if choice is basis and provider is not None and provider.active in _PROVIDER_FLIP:
        left_out.append(_PROVIDER_FLIP[provider.active])
    return Switch(read.requirement, read.spec_id, choice.axis, option, ", ".join(left_out) or None)


def flow_switches(reads: Sequence[Read]) -> list[Switch]:
    """Each read's flow switch, one per spec id.

    Raises:
        NoAlternativeError: No read has one, or one has no other reading.
    """
    switches: dict[str, Switch] = {}
    for read in reads:
        switch = flow_switch(read)
        if switch is not None:
            switches.setdefault(read.spec_id, switch)
    if not switches:
        raise NoAlternativeError("no read offers a basis or provider choice")
    return list(switches.values())


def flow_flip(
    payload: Mapping[str, Any],
    reads: Sequence[Read],
    switches: Sequence[Switch],
    compiled: Mapping[str, Compiled],
) -> tuple[dict[str, Any], list[Op]]:
    """`payload` re-pinned to each switch's compiled spec (`compiled`, by the switched
    read's spec id), with a provider switch's option as the read's `scope_options`."""
    body = json.loads(json.dumps(payload))
    ops: list[Op] = []
    by_spec = {switch.spec_id: switch for switch in switches}
    done: set[str] = set()
    for read in reads:
        switch = by_spec.get(read.spec_id)
        if switch is None:
            continue
        if read.spec_id not in done:
            body, op = _repin(body, read, compiled[read.spec_id].spec_id, FLOW)
            ops.append(op)
            done.add(read.spec_id)
        elif not _requirement(body, read.requirement).get("source_spec_id"):
            body, op = _repin(body, read, compiled[read.spec_id].spec_id, FLOW)
            ops.append(op)
        if switch.axis == "provider":
            _requirement(body, read.requirement)["scope_options"] = [switch.option]
    return body, ops


# --- years ---------------------------------------------------------------------------


def _last_year(period: object) -> int:
    """The last year a `time_period` cell covers: its own, or a range's end
    (`2010/2024`), as a step reducing several years labels it."""
    return int(str(period).split("/")[-1][:4])


def last_period(payload: Mapping[str, Any], result: Mapping[str, Any]) -> int | None:
    """A: the last period the reference's answered tables hold, else the last end
    its dataset reads ask for."""
    answered = {o for answer in payload.get("answered") or () for o in answer.get("outputs") or ()}
    periods = [
        _last_year(row["key"][table["columns"].index("time_period")])
        for table in result.get("tables") or ()
        if table["step"] in answered and "time_period" in table["columns"]
        for row in table["rows"]
    ]
    if periods:
        return max(periods)
    ends = [
        r["period"]["end"]
        for r in payload["evidence_requirements"]
        if r["kind"] == "dataset" and (r.get("period") or {}).get("end") is not None
    ]
    return max(ends, default=None)


def _block_end(block: Mapping[str, Any]) -> int | None:
    """The newest year `block`'s series holds, read from its download or coverage
    window, else its headline's recent years. A block whose identity requests a
    window with an end states only that end, so it gives none."""
    identity = (block.get("definition") or {}).get("identity") or {}
    if (identity.get("requested_window") or {}).get("end_year") is not None:
        return None
    resolved = block.get("resolved") or {}
    for window in (
        (resolved.get("download") or {}).get("window"),
        (resolved.get("coverage") or {}).get("window"),
    ):
        if isinstance(window, Mapping) and isinstance(window.get("end_year"), int):
            return window["end_year"]
    years = [
        y["year"]
        for y in (resolved.get("headline") or {}).get("recent_years") or ()
        if isinstance(y.get("year"), int)
    ]
    return max(years, default=None)


def newest_period(blocks: Iterable[Mapping[str, Any]]) -> int | None:
    """N: the newest period every one of `blocks` holds; `None` when one states none
    (`_block_end`)."""
    ends = [_block_end(block) for block in blocks]
    if not ends or None in ends:
        return None
    return min(e for e in ends if e is not None)


PROBE_LABEL = "years probe"


def probe_payload(payload: Mapping[str, Any], *, end: int) -> dict[str, Any]:
    """The probe that finds N where no block states it: `payload`'s dataset reads
    alone, each asking for the years to `end` (A + 1, the one later year a flip can
    reach), answering every ask the payload answers with the series themselves
    (`answer_mode` `series`). A read open at its end is closed at `end`, since an
    open end needs a pin a search recorded. Decisions no kept read cites go, with
    each fixing its years. A read across an axis (`across`, a rank's donors) answers
    an ask only as a total, so it is summed by year (an `aggregate` step), and that
    total, with a row in each year some member holds, answers in its place."""
    body = json.loads(json.dumps(payload))
    kept = [r for r in body["evidence_requirements"] if r["kind"] == "dataset"]
    for requirement in kept:
        period = requirement.get("period") or {}
        if period.get("end") is not None and period["end"] < end:
            period["end"] = end
        requirement.pop("period_end_open", None)
    _drop_decisions(body, _YEAR_FIXES)
    cited = {i for r in kept for i in r.get("decision_ids") or ()}
    body["decisions"] = [d for d in body.get("decisions") or () if d["slot"] in cited]
    totals = [
        {
            "kind": "aggregate",
            "id": f"{r['id']}_years",
            "input_id": r["id"],
            "reduction": "sum",
            "group_by": ["period"],
        }
        for r in kept
        if r.get("across")
    ]
    summed = {t["input_id"]: t["id"] for t in totals}
    body["evidence_requirements"] = [*kept, *totals]
    outputs = [summed.get(r["id"], r["id"]) for r in kept]
    body["answered"] = [{**answer, "outputs": outputs} for answer in body.get("answered") or ()]
    body["answer_mode"] = "series"
    return body


def probe_newest(probe: Mapping[str, Any], result: Mapping[str, Any]) -> int | None:
    """N from the probe's run: the newest period every answered output holds;
    `None` when one answered no period."""
    tables = {t["step"]: t for t in result.get("tables") or ()}
    ends = []
    for output in probe["answered"][0]["outputs"]:
        table = tables.get(output)
        if table is None or "time_period" not in table["columns"]:
            return None
        at = table["columns"].index("time_period")
        periods = [_last_year(row["key"][at]) for row in table["rows"]]
        if not periods:
            return None
        ends.append(max(periods))
    return min(ends, default=None)


def _move_year_decisions(payload: dict[str, Any], year: int) -> None:
    for decision in payload.get("decisions") or ():
        if not set(decision.get("fixes") or ()) & _YEAR_FIXES:
            continue
        option = next(
            (o for o in decision["options"] if o.split(",")[0].strip() == str(year)), None
        )
        if option is None:
            raise NoAlternativeError(f"decision {decision['slot']} offers no option for {year}")
        decision["chosen"] = option


def _end_flip(payload: dict[str, Any], kind: YearKind, a: int, n: int | None) -> None:
    if n is None:
        raise NoAlternativeError("no read states the newest period dev holds")
    if n <= a:
        raise NoAlternativeError(f"the data ends at {a}, the reference's last period")
    for requirement in payload["evidence_requirements"]:
        period = requirement.get("period")
        if period and period.get("end") is not None and period["end"] < n:
            if kind is YearKind.PAST and period.get("start") is not None:
                period["start"] += n - period["end"]
            period["end"] = n
        end = requirement.get("window_end")
        if end is not None and end < n:
            start = requirement.get("window_start")
            if start is not None and (start == end or kind is YearKind.PAST):
                requirement["window_start"] = start + n - end
            requirement["window_end"] = n
    _move_year_decisions(payload, n)


def _since_flip(payload: dict[str, Any]) -> None:
    starts = [
        value
        for r in payload["evidence_requirements"]
        for value in ((r.get("period") or {}).get("start"), r.get("window_start"))
        if value is not None
    ]
    if not starts:
        raise NoAlternativeError("no read states a start")
    since = min(starts)
    for requirement in payload["evidence_requirements"]:
        period = requirement.get("period")
        if period and period.get("start") == since:
            period["start"] = since + 1
        if requirement.get("window_start") == since:
            requirement["window_start"] = since + 1


def years_flip(
    payload: Mapping[str, Any], flips: Collection[str], *, kind: YearKind, a: int, n: int | None
) -> dict[str, Any]:
    """`payload` under the year flips among `flips` (`YEARS`, `SINCE`, `END`).

    Raises:
        NoAlternativeError: An end flip where N is not past A or is unknown, or a
            year decision with no option naming N.
    """
    body = json.loads(json.dumps(payload))
    if SINCE in flips:
        _since_flip(body)
    if END in flips or (YEARS in flips and kind is not YearKind.SINCE):
        _end_flip(body, kind, a, n)
    return body


# --- one label -----------------------------------------------------------------------


@dataclass(frozen=True)
class Alternative:
    """One label's payload, the pin edits each axis made, the flow switches, the
    unit price moved the reads to, and the end year an end flip reaches."""

    label: str
    payload: dict[str, Any]
    ops: tuple[Op, ...] = ()
    switches: tuple[Switch, ...] = ()
    unit: Mapping[str, Any] | None = None
    end: int | None = None


def derive(
    label: str,
    payload: Mapping[str, Any],
    reads: Sequence[Read],
    *,
    kind: YearKind | None = None,
    a: int | None = None,
    n: int | None = None,
    switches: Sequence[Switch] = (),
    compiled: Mapping[str, Compiled] | None = None,
) -> Alternative:
    """The alternative `label` names: flow, then price over the compiled blocks, then
    years.

    Raises:
        NoAlternativeError: A flip the label names has none for this task.
    """
    flips = flips_in(label)
    body = json.loads(json.dumps(payload))
    ops: list[Op] = []
    unit = end = None
    priced = list(reads)
    if FLOW in flips:
        if not switches:
            raise NoAlternativeError("no read offers a basis or provider choice")
        compiled = compiled or {}
        if missing := [s.spec_id for s in switches if s.spec_id not in compiled]:
            raise NoAlternativeError(f"no compiled switch for {missing}")
        body, ops = flow_flip(body, reads, switches, compiled)
        priced = [
            replace(r, block=compiled[r.spec_id].block) if r.spec_id in compiled else r
            for r in reads
        ]
    if PRICE in flips:
        body, price_ops, unit = price_flip(body, _repinned(priced, ops))
        ops += price_ops
    if {YEARS, SINCE, END} & set(flips):
        if kind is None or a is None:
            raise NoAlternativeError("the task has no year reading")
        body = years_flip(body, flips, kind=kind, a=a, n=n)
        if END in flips or (YEARS in flips and kind is not YearKind.SINCE):
            end = n
    return Alternative(label, body, tuple(ops), tuple(switches) if FLOW in flips else (), unit, end)


def _repinned(reads: Sequence[Read], ops: Sequence[Op]) -> list[Read]:
    """`reads` with each spec id the flow ops moved, so a later re-pin finds its pin."""
    moved = {op.old: op.new for op in ops if op.old is not None}
    return [replace(r, spec_id=moved.get(r.spec_id, r.spec_id)) for r in reads]


# --- checks --------------------------------------------------------------------------


def owned_faults(reference: Mapping[str, Any], alternative: Alternative) -> list[str]:
    """Each way `alternative` differs from `reference` outside the fields its label's
    axes own, and whether it differs at all."""
    label = alternative.label
    axes = {_axis(flip) for flip in flips_in(label)}
    if alternative.payload == reference:
        return [f"{label}: identical to the reference"]
    faults = [f"{label}: {op.axis} edits a pin" for op in alternative.ops if op.axis not in axes]
    body: dict[str, Any] = dict(alternative.payload)
    for op in reversed(alternative.ops):
        body = _undo(body, op)
    faults += [
        f"{label}: moves {key}"
        for key in sorted((set(body) | set(reference)) - {"evidence_requirements", "decisions"})
        if body.get(key) != reference.get(key)
    ]
    faults += _decision_faults(label, reference, body, axes)
    ref_reqs, alt_reqs = reference["evidence_requirements"], body["evidence_requirements"]
    if [r["id"] for r in ref_reqs] != [r["id"] for r in alt_reqs]:
        return [*faults, f"{label}: moves the requirements"]
    dropped = {d["slot"] for d in reference.get("decisions") or ()} - {
        d["slot"] for d in body.get("decisions") or ()
    }
    for ref, alt in zip(ref_reqs, alt_reqs, strict=True):
        for key in sorted(set(ref) | set(alt)):
            if ref.get(key) == alt.get(key):
                continue
            if key == "decision_ids" and [
                i for i in ref.get(key) or () if i not in dropped
            ] == list(alt.get(key) or ()):
                continue
            if _REQUIREMENT_OWNERS.get(key) not in axes:
                faults.append(f"{label}: moves {ref['id']}.{key}")
    return faults


def _decision_faults(
    label: str, reference: Mapping[str, Any], body: Mapping[str, Any], axes: Collection[str]
) -> list[str]:
    owned = (_UNIT_FIXES if PRICE in axes else set()) | (_YEAR_FIXES if YEARS in axes else set())
    ref = {d["slot"]: d for d in reference.get("decisions") or ()}
    alt = {d["slot"]: d for d in body.get("decisions") or ()}
    faults = [f"{label}: adds decision {slot}" for slot in alt.keys() - ref.keys()]
    for slot, decision in ref.items():
        fixes = set(decision.get("fixes") or ())
        if slot not in alt:
            if not fixes or not fixes <= owned or not fixes & _UNIT_FIXES:
                faults.append(f"{label}: drops decision {slot}")
            continue
        moved = {k for k in set(decision) | set(alt[slot]) if decision.get(k) != alt[slot].get(k)}
        if moved and (moved != {"chosen"} or YEARS not in axes or not fixes & _YEAR_FIXES):
            faults.append(f"{label}: moves decision {slot}")
    return faults


def figure_shape(
    payload: Mapping[str, Any], result: Mapping[str, Any]
) -> list[tuple[str, bool, bool]]:
    """Where a result's key figures sit (`key_figures._found`): each figure's step,
    whether it is a percentage, and whether it names a member. `key_figures.extract`
    pairs an alternative's figures with the reference's by position."""
    return [(f.step, f.percent, f.member is not None) for f in key_figures._found(payload, result)]


def run_faults(
    alternative: Alternative,
    reference_reads: Mapping[str, Read],
    reads: Mapping[str, Read],
    *,
    reference_shape: Sequence[tuple[str, bool, bool]],
    shape: Sequence[tuple[str, bool, bool]],
    last: int | None,
) -> list[str]:
    """Each way the alternative's run (`reads` by requirement id, the figure `shape`,
    the `last` period of its answered tables) misses its label, against the
    reference run's."""
    label = alternative.label
    axes = {_axis(flip) for flip in flips_in(label)}
    faults: list[str] = []
    if list(shape) != list(reference_shape):
        faults.append(f"{label}: figures sit at {list(shape)}, not {list(reference_shape)}")
    if alternative.end is not None and last != alternative.end:
        faults.append(f"{label}: the answer ends at {last}, not {alternative.end}")
    switched = {s.spec_id: s for s in alternative.switches}
    if reference_reads.keys() != reads.keys():
        return [*faults, f"{label}: reads {sorted(reads)}, not {sorted(reference_reads)}"]
    for requirement, ref in reference_reads.items():
        read = reads[requirement]
        where = f"{label}: {requirement}"
        if FLOW not in axes and read.measure_key != ref.measure_key:
            faults.append(f"{where} measures another thing")
        unit = (read.currency, read.prices, read.base_year)
        if PRICE in axes and ref.currency is not None:
            wanted = alternative.unit or {}
            if unit != (wanted.get("currency"), wanted.get("prices"), wanted.get("base_year")):
                faults.append(f"{where} reads {unit}, not {dict(wanted)}")
        elif unit != (ref.currency, ref.prices, ref.base_year):
            faults.append(f"{where} reads {unit}, not {(ref.currency, ref.prices, ref.base_year)}")
        switch = switched.get(ref.spec_id)
        if switch is not None and read.base_spec_id != ref.base_spec_id:
            faults.append(f"{where} reads another base")
        wanted_options = dict(ref.options)
        if switch is not None:
            wanted_options[switch.axis] = switch.option
        if dict(read.options) != wanted_options:
            faults.append(f"{where} holds {dict(read.options)}, not {wanted_options}")
    return faults


# --- the gate ------------------------------------------------------------------------


def label_faults(
    task_id: str, axes: Sequence[str], held: Collection[str], waivers: Mapping[str, str]
) -> list[str]:
    """Each expected label the task holds no result for and no waiver names with a
    reason."""
    return [
        f"{task_id}: no {label!r}"
        for label in expected_labels(task_id, axes)
        if label not in held and not str(waivers.get(label) or "").strip()
    ]


CAP_WAIVER = "cap"


def cap_faults(
    task_id: str, figures: Sequence[key_figures.KeyFigure], waivers: Mapping[str, str]
) -> list[str]:
    """Each figure holding more than `MAX_VALUES` values, unless the task's waivers
    give a reason under `CAP_WAIVER`, as a question that reads two ways does."""
    if str(waivers.get(CAP_WAIVER) or "").strip():
        return []
    return [
        f"{task_id}: figure {i} ({f.step}) holds {len(f.values)} values"
        for i, f in enumerate(figures)
        if len(f.values) > MAX_VALUES
    ]
