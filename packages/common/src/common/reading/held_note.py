"""The sentences that say a read drew, or stopped short of, partial or projected years.

A read leaves those years out unless its window opts in. A reply's closing line and a card's label
state the sentences. What a model reads states each run as a terse data line that a reply cannot
lift whole, so the reply says the run once, in the code's closing line.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from common.apis.held_back import (
    HeldBack,
    ReportedShare,
    held_back_of,
    reaches_left_out,
    read_end,
)
from common.reading.periods import period_year

_UNNAMED_SOURCE = "the source"

NO_PROJECTIONS_NOTE = "The data holds no projections."


def held_back_note(run: HeldBack) -> str:
    years = _years(run.start_year, run.end_year)
    if run.kind == "projected":
        return (
            f"{_capitalised(_source_name(run.source_name))} also publishes projections"
            f" for {years}, which these figures leave out."
        )
    share = run.reported_share
    shared = f" ({_share_words(share)})" if share is not None else ""
    verb = "is" if run.start_year == run.end_year else "are"
    return (
        f"{years} {verb} partly reported{shared} and {verb} left out of these figures,"
        f" which end in {run.start_year - 1}."
    )


def pertinent(run: HeldBack, requested_window: object) -> bool:
    """Whether `run` is worth stating beside a read that asked for `requested_window`.

    Only a closed range that misses the run drops it. A `latest` or open ask would have drawn it.
    """
    if not isinstance(requested_window, Mapping) or requested_window.get("kind") != "range":
        return True
    first, last = (
        period_year(requested_window.get("start_year")),
        period_year(requested_window.get("end_year")),
    )
    if first is None or last is None:
        return True
    return run.start_year <= last and run.end_year >= first


def served_note(run: HeldBack) -> str:
    years = _years(run.start_year, run.end_year)
    if run.kind == "projected":
        return (
            f"Figures for {years} are {_projections_of(run.source_name)}."
            f" The latest reported year is {run.start_year - 1}."
        )
    share = run.reported_share
    shared = f": {_share_words(share)}" if share is not None else ""
    verb = "is" if run.start_year == run.end_year else "are"
    return (
        f"{years} {verb} partly reported{shared}. The newest complete year is {run.start_year - 1}."
    )


def held_fact_line(run: HeldBack) -> str:
    """Such as "held: 2025 partial, 0.5% of 2024 value reported, left out"."""
    years = (
        str(run.start_year)
        if run.start_year == run.end_year
        else (f"{run.start_year}-{run.end_year}")
    )
    if run.kind == "projected":
        what = f"{years} projected" + (f" ({run.source_name})" if run.source_name else "")
    elif (share := run.reported_share) is not None:
        what = f"{years} partial, {_percent(share.share)} of {share.against} {share.basis} reported"
    else:
        what = f"{years} partial"
    return f"held: {what}, {'served' if run.served else 'left out'}"


class HeldFact(BaseModel):
    """One partial or projected run of years a read drew (`served`) or left out, with
    its sentence (`note`) and the data line a model reads (`line`). `start` and `end`
    are period labels; `source` is the provenance of the source that marks or continues
    the run and `source_name` its catalogue name, where stated; `share`, `basis` and
    `against` are a partial run's `ReportedShare`. A run is one per kind and source
    (`merge_held`)."""

    model_config = ConfigDict(frozen=True)
    kind: Literal["partial", "projected"]
    start: str
    end: str
    source: str
    served: bool
    note: str
    line: str
    source_name: str | None = Field(default=None, exclude_if=lambda name: name is None)
    share: float | None = Field(default=None, exclude_if=lambda share: share is None)
    basis: Literal["value", "series"] | None = Field(
        default=None, exclude_if=lambda basis: basis is None
    )
    against: int | None = Field(default=None, exclude_if=lambda against: against is None)


def held_back_fact(run: HeldBack) -> HeldFact:
    share = run.reported_share
    return HeldFact(
        kind=run.kind,
        start=str(run.start_year),
        end=str(run.end_year),
        source=run.source,
        served=run.served,
        note=served_note(run) if run.served else held_back_note(run),
        line=held_fact_line(run),
        source_name=run.source_name,
        share=share.share if share else None,
        basis=share.basis if share else None,
        against=share.against if share else None,
    )


def _held_facts(manifest: Mapping[str, Any]) -> list[HeldFact]:
    """One fact per run, whatever its window, since a card decides reach against the window it
    draws.

    A served run ends where the read's window ends inside it. Its first year stays whole, since the
    year before is the latest reported one.
    """
    coverage = manifest.get("coverage")
    coverage = coverage if isinstance(coverage, Mapping) else {}
    definition = manifest.get("definition")
    label = definition.get("spec_id") if isinstance(definition, Mapping) else None
    window = coverage.get("window")
    end = window.get("end_year") if isinstance(window, Mapping) else None
    last = end if isinstance(end, int) else None
    return [
        held_back_fact(read_end(run, last_year=last))
        for run in held_back_of(coverage, label=str(label) if label else None)
    ]


def merge_held(facts: Iterable[HeldFact]) -> list[HeldFact]:
    """One per kind and source, drawn where any fact of it is. Drawn runs come first."""
    groups: dict[tuple[str, str], list[HeldFact]] = {}
    for fact in facts:
        groups.setdefault((fact.kind, fact.source), []).append(fact)
    merged: list[HeldFact] = []
    for group in groups.values():
        kept = [fact for fact in group if fact.served] or group
        newest = max(kept, key=lambda fact: int(fact.end))
        share = (
            ReportedShare(basis=newest.basis, share=newest.share, against=newest.against)
            if newest.basis is not None and newest.share is not None and newest.against is not None
            else None
        )
        run = HeldBack(
            kind=newest.kind,
            served=newest.served,
            source=newest.source,
            source_name=newest.source_name,
            start_year=min(int(fact.start) for fact in kept),
            end_year=int(newest.end),
            reported_share=share,
        )
        merged.append(held_back_fact(run))
    return sorted(merged, key=lambda fact: not fact.served)


def held_runs(manifests: Iterable[Mapping[str, Any]]) -> list[HeldFact]:
    """A run keeps its first year whatever window a card draws."""
    return merge_held(fact for manifest in manifests for fact in _held_facts(manifest))


def drawn_window(
    drawn: Mapping[str, Any], manifests: Iterable[Mapping[str, Any]]
) -> Mapping[str, Any]:
    """Falls back to the `manifests`' span, so a table with no window reaches only its reads' runs."""
    if period_year(drawn.get("end")) is not None:
        return drawn
    windows = [
        window
        for manifest in manifests
        if isinstance(coverage := manifest.get("coverage"), Mapping)
        if isinstance(window := coverage.get("window"), Mapping)
    ]
    starts = [year for window in windows if isinstance(year := window.get("start_year"), int)]
    ends = [year for window in windows if isinstance(year := window.get("end_year"), int)]
    if not ends or len(ends) < len(windows):
        return drawn
    return {
        "start": str(min(starts)) if starts and len(starts) == len(windows) else None,
        "end": str(max(ends)),
    }


def held_period(fact: HeldFact) -> dict[str, Any]:
    """As a wire `HeldPeriod` (`harness.wire.base.Freshness.held`)."""
    return {
        "status": fact.kind,
        "start": fact.start,
        "end": fact.end,
        "served": fact.served,
        "source_name": fact.source_name,
        "share": fact.share,
        "basis": fact.basis,
        "against": str(fact.against) if fact.against is not None else None,
    }


def reaches(period: Mapping[str, Any], *, drawn: Mapping[str, Any]) -> bool:
    """True where the run names no year or `drawn` no end."""
    first, last = period_year(drawn.get("start")), period_year(drawn.get("end"))
    start, end = period_year(period.get("start")), period_year(period.get("end"))
    if start is None or end is None or last is None:
        return True
    if not period.get("served"):
        return reaches_left_out(start, last_year=last)
    return (first is None or end >= first) and start <= last


def held_period_notes(runs: Iterable[Mapping[str, Any]]) -> list[str]:
    return list(dict.fromkeys(fact.note for fact in held_period_facts(runs)))


def held_period_facts(runs: Iterable[Mapping[str, Any]]) -> list[HeldFact]:
    """A left-out run is dropped where a card drew the same run."""
    facts: list[HeldFact] = []
    for run in runs:
        kind = run.get("status")
        start, end = period_year(run.get("start")), period_year(run.get("end"))
        if kind not in ("partial", "projected") or start is None:
            continue
        held = HeldBack(
            kind=kind,
            served=bool(run.get("served")),
            source=str(run.get("source") or ""),
            source_name=run.get("source_name"),
            start_year=start,
            end_year=end if end is not None and end >= start else start,
            reported_share=_period_share(run) if kind == "partial" else None,
        )
        facts.append(held_back_fact(held))
    return merge_held(facts)


def _period_share(period: Mapping[str, Any]) -> ReportedShare | None:
    against = period_year(period.get("against"))
    if period.get("share") is None or against is None:
        return None
    try:
        return ReportedShare.model_validate(
            {"share": period["share"], "basis": period.get("basis"), "against": against}
        )
    except ValidationError:
        return None


def holds_projections(manifest: Mapping[str, Any]) -> bool:
    """Served or left out."""
    coverage = manifest.get("coverage")
    return isinstance(coverage, Mapping) and any(
        run.kind == "projected" for run in held_back_of(coverage)
    )


def _years(start: int, end: int) -> str:
    return str(start) if start == end else f"{start} to {end}"


def _share_words(share: ReportedShare) -> str:
    return f"{_percent(share.share)} of {share.against}'s {share.basis} so far"


def _percent(share: float) -> str:
    """The card label's wording, such as "less than 0.1%" for a share under 0.05%."""
    value = share * 100
    if 0 < value < 0.05:
        return "less than 0.1%"
    if value < 10:
        return f"{round(value, 1):g}%"
    return f"{round(value)}%"


def _source_name(name: str | None) -> str:
    return name if name else _UNNAMED_SOURCE


def _capitalised(name: str) -> str:
    return "The source" if name == _UNNAMED_SOURCE else name


def _projections_of(name: str | None) -> str:
    return f"{name} projections" if name else f"{_UNNAMED_SOURCE}'s projections"
