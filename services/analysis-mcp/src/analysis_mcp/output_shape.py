"""What a verb's result frame holds, as `common.next_moves.FrameFacts`.

`output_shape(summary)` reads a call's `VerbSummary` and states only what the frame's
own fields settle, so `common.next_moves.valid_moves` names the moves that frame admits.
A fact the summary cannot settle stays unknown, which leaves out the moves that fact
guards.

Counts come from what the summary states whole: `rows`, and a list of per-row entries
only when its length equals `rows`. Each list is read by the entries it shows
(`analysis_mcp.summary.Bounded.shown`), so a list cut short of its count never
matches; a rank's are the ranks each block shows. A distinct count of a role column comes from
those entries' keys. The periods are counted from the same entries. An `aggregate`
without time grouping gives every row one `period_label`, so it holds one period, a
calendar year when it summed one year and a span otherwise. A `growth` or a collapsing
`rank` over several periods states no such label, so its period count is unknown.

The first and last year are the earliest and latest of those periods when each is a
calendar year. The last year is cut at the `complete_through` dfo-apis states in the
summary's `move_facts`, the last period no root serves partly reported or projected, by
the rule `get_data` cuts its own years by (`common.move_facts.complete_years`), so a
`rank` or `growth` call never ends in such a period. A summary that states no
`complete_through`, from a dfo-apis that serves no move facts or a result whose first
period is partial, states no year, and its line offers no `rank` or `growth` call. A
`rank` over one period states no year either, since a `rank` on that period would
rebuild it.

An `aggregate` or `rank` result adds up across rows only under `aggregation="sum"` over
values the summary's `move_facts.additive_across_entities` states additive, so a mean,
minimum or maximum, or a sum over values that state otherwise or nothing, offers no
`aggregate` or `share_of` of it. A `rank` with no
`aggregation` and a `growth` keep or difference their input's values, which add up only
where the summary's `move_facts.additive_across_entities` says so.

A `compare` or `sum_of` paired with `on` (`PairedFacts`) holds one row per paired
member and period, under the data side's columns, so its cells give the counts, the
periods and the endpoints when they number `rows`. Its values are a difference or a
sum of each member's two values, which add up across members only where the summary's
`move_facts.additive_across_entities` says so.

A complete `growth` call needs an entity, one value of every role, with rows in both
its first and last year. Those come from the same per-row entries, one per row with its
period; without them `growth` is offered by name only.

Whether a role's places mix levels (`place_levels_mixed`) comes from the frame's columns
alone (`common.place_type.pooling_refused_by_columns`): a flow party role without its
`{role}_party_kind` column mixes, any other role without its `{role}_type` column cannot,
and a role whose verdict turns on its enrichment cells is left unknown.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import Any

from common.materialisation import FrameRef
from common.move_facts import calendar_year, complete_years
from common.next_moves import FrameFacts, RoleFacts
from common.place_type import pooling_refused_by_columns, role_columns
from dfo_analysis_engine.unit_refs import PERCENT_UNIT
from dfo_frame_grammar.grammar import ComposedUnit, UnitCell

from analysis_mcp.summary import (
    AggregateFacts,
    CompareFacts,
    FilterFacts,
    GrowthFacts,
    JoinFacts,
    KeyPairs,
    PairedFacts,
    QuotientOfFacts,
    RankFacts,
    ShareOfFacts,
    SumOfFacts,
    VerbSummary,
)

_TIME = "time_period"

# The distinct values each column holds, for a column every entry names.
type Cells = Mapping[str, frozenset[str]]


def output_shape(summary: VerbSummary) -> FrameFacts:
    """The facts of `summary`'s result frame that `valid_moves` reads.

    A result of no rows admits no move. A summary that states `detail_omitted` in place
    of its result states only its header, so every fact the result would settle stays
    unknown and the frame admits only the moves its rows and role columns allow. A
    summary that leaves `role_keys` unstated says nothing of its role columns, so every
    fact the result would settle per role stays unknown in the same way.
    """
    columns = {} if summary.role_keys is None else _role_verdicts(summary.role_keys)
    base = _Shape(summary=summary, columns=columns)
    if summary.result is None or summary.role_keys is None:
        return base.facts(
            unit_count=None,
            composed_unit=None,
            ordinal=None,
            dimensionless=None,
            additive=None,
        )
    shape = _SHAPES.get(type(summary.result))
    if shape is None:
        raise TypeError(f"no output shape for a {type(summary.result).__name__}")
    return shape(base, summary.result)


class _Shape:
    """A summary and its role columns, with the `FrameFacts` they build."""

    def __init__(self, *, summary: VerbSummary, columns: Mapping[str, bool | None]) -> None:
        self.summary = summary
        # Each role column, and whether pooling its values refuses `place_levels_mixed`.
        self.columns = columns

    def facts(
        self,
        *,
        cells: Cells | None = None,
        periods: Collection[str] | None = None,
        timed: Sequence[KeyPairs] | None = None,
        unit_count: int | None,
        composed_unit: bool | None,
        ordinal: bool | None,
        dimensionless: bool | None,
        additive: bool | None,
        facets_uniform: bool | None = None,
    ) -> FrameFacts:
        summary = self.summary
        cells = cells or {}
        first, last = _complete_years(periods, summary)
        if summary.derived and summary.derived.get("ordinal"):
            ordinal = True
        # A derived marker states a ratio result whatever the verb.
        if summary.derived and summary.derived.get("dimensionless"):
            dimensionless = True
        return FrameFacts(
            frame_ref=FrameRef(spec_id=summary.spec_id, content_version=summary.content_version),
            rows=summary.rows,
            roles=tuple(
                RoleFacts(
                    column=column,
                    count=len(cells[column]) if column in cells else None,
                    mixed_place_levels=mixed,
                )
                for column, mixed in self.columns.items()
            ),
            first_year=first,
            last_year=last,
            growth_end_years=_end_years(timed, rows=summary.rows, first=first),
            period_count=None if periods is None else len(periods),
            unit_count=unit_count,
            composed_unit=composed_unit,
            ordinal=ordinal,
            dimensionless=dimensionless,
            additive=additive,
            facets_uniform=facets_uniform,
            stat_var_count=summary.stat_var_count,
        )


def _role_verdicts(role_keys: Sequence[str]) -> dict[str, bool | None]:
    """The role columns of `role_keys` (`common.place_type.role_columns`), each with
    whether pooling its values refuses `place_levels_mixed`, as the columns settle it."""
    return {role: pooling_refused_by_columns(role, role_keys) for role in role_columns(role_keys)}


def _cells(entries: Sequence[KeyPairs], *, rows: int) -> Cells:
    """The distinct values of each column in `entries`' keys. Empty unless `entries`
    holds one entry per row and every entry names the same columns."""
    if len(entries) != rows or not entries:
        return {}
    names = {column for column, _ in entries[0]}
    if any({column for column, _ in entry} != names for entry in entries):
        return {}
    return {
        column: frozenset(value for entry in entries for name, value in entry if name == column)
        for column in names
    }


def _complete_years(
    periods: Collection[str] | None, summary: VerbSummary
) -> tuple[str | None, str | None]:
    """The earliest and latest of `periods` when each is a calendar year, the latest cut
    at the summary's `complete_through` (`common.move_facts.complete_years`)."""
    if not periods or not all(calendar_year(p) for p in periods):
        return None, None
    return complete_years(int(min(periods)), int(max(periods)), summary.move_facts)


def _percent(unit: UnitCell | None) -> bool:
    return unit == PERCENT_UNIT


def _composed(unit: UnitCell | None) -> bool:
    return isinstance(unit, ComposedUnit)


def _adds_up(aggregation: object, summary: VerbSummary) -> bool | None:
    """Whether values reduced by `aggregation` add up across rows: a sum's do, and a
    mean's, a minimum's or a maximum's do not. A sum adds up only where the summary
    says its input's values do (`_stated_additive`), since a sum of values that do not
    add up across entities does not either. With no `aggregation` the values are the
    input's, with the same condition."""
    stated = _stated_additive(summary)
    if aggregation is None:
        return stated
    return aggregation == "sum" and stated is True


def _stated_additive(summary: VerbSummary) -> bool | None:
    """Whether the summary's move facts say the result's values add up across
    entities, `None` where they say nothing."""
    return summary.move_facts.additive_across_entities if summary.move_facts else None


def _end_years(
    timed: Sequence[KeyPairs] | None, *, rows: int, first: str | None
) -> frozenset[str] | None:
    """The periods in which some entity of `first` also holds a row, from `timed`, one
    entry per row with its `time_period` pair. An entity is an entry's other pairs. `None`
    when `timed` is not one entry per row or names no `first`."""
    if first is None or timed is None or len(timed) != rows or not timed:
        return None
    by_entity: dict[KeyPairs, set[str]] = {}
    for entry in timed:
        period = next((value for name, value in entry if name == _TIME), None)
        if period is None:
            return None
        key = tuple(pair for pair in entry if pair[0] != _TIME)
        by_entity.setdefault(key, set()).add(period)
    return frozenset(
        period for periods in by_entity.values() if first in periods for period in periods
    )


def _with_time(entries: Sequence[KeyPairs], periods: Sequence[str]) -> list[KeyPairs]:
    """Each entry with the period of its row as a `time_period` pair."""
    return [(*entry, (_TIME, period)) for entry, period in zip(entries, periods, strict=True)]


def _aggregate(base: _Shape, result: AggregateFacts) -> FrameFacts:
    rows = base.summary.rows
    entries = [summary.group_key for summary in result.group_summaries.shown]
    cells = _cells(entries, rows=rows)
    # Under time grouping every row carries its own year. Without it every row carries
    # the one label, which names a year only when it is one.
    periods = cells.get(_TIME)
    if periods is None and result.period_label is not None:
        periods = frozenset({result.period_label})
    return base.facts(
        cells=cells,
        periods=periods,
        timed=entries,
        unit_count=1,
        composed_unit=_composed(result.resolved_unit),
        dimensionless=_percent(result.resolved_unit),
        additive=_adds_up(base.summary.parameters.get("aggregation"), base.summary),
        facets_uniform=True,
        ordinal=False,
    )


def _growth(base: _Shape, result: GrowthFacts) -> FrameFacts:
    cells = _cells([g.entity_key for g in result.entity_growths.shown], rows=base.summary.rows)
    # A relative rate is a ratio of values and carries no unit. An absolute change keeps
    # the input's, composed or not. Each row is a span, so no period is counted.
    composed = result.change == "absolute" and _composed(result.resolved_unit)
    return base.facts(
        cells=cells,
        unit_count=1,
        composed_unit=composed,
        dimensionless=result.change == "relative" or _percent(result.resolved_unit),
        # A change between periods adds up only as its input's values do.
        additive=_stated_additive(base.summary),
        facets_uniform=True,
        ordinal=False,
    )


def _rank(base: _Shape, result: RankFacts) -> FrameFacts:
    rows = base.summary.rows
    # The ranks each block shows: every rank within the limit when no block holds more
    # than `LIST_CAP`, and then they number `rows`.
    kept = result.entity_ranks.shown
    window = result.periods_in_window
    window_periods = window.shown if window.complete else None
    if result.per_period:
        entries = _with_time([r.entity_key for r in kept], [r.time_period for r in kept])
        periods = window_periods
    else:
        entries = [r.entity_key for r in kept]
        # Every row carries the one label, a period only for a window of one period.
        periods = window_periods if window.count == 1 else None
    facts = base.facts(
        cells={c: v for c, v in _cells(entries, rows=rows).items() if c != _TIME},
        periods=periods,
        timed=entries if result.per_period else None,
        unit_count=1,
        composed_unit=_composed(result.resolved_unit),
        # A limited per-period rank keeps the measured values and writes no marker.
        ordinal=result.per_period and result.limit is None,
        dimensionless=_percent(result.resolved_unit),
        additive=_adds_up(result.aggregation, base.summary),
        facets_uniform=True,
    )
    # Over one period, the only complete `rank` ranks the ranked role on that period,
    # which rebuilds this result, and no `growth` spans one year. A limited per-period
    # rank keeps a different top `limit` in each period, so its entities lack the
    # endpoints a `growth` reads. Neither states a year.
    if window.count == 1 or (result.per_period and result.limit is not None):
        return replace(facts, first_year=None, last_year=None)
    return facts


def _compare(base: _Shape, result: CompareFacts) -> FrameFacts:
    comparisons = result.period_comparisons
    # Periods come from a result of one row per period. A keyed result has no complete
    # list.
    periods = (
        result.intersected_periods.shown
        if not base.columns
        and comparisons.complete
        and comparisons.count == base.summary.rows
        and result.intersected_periods.complete
        else None
    )
    same_unit = result.left_resolved_unit == result.right_resolved_unit
    return base.facts(
        periods=periods,
        # With no role, the one series holds a row in each period.
        timed=(None if periods is None else [((_TIME, c.time_period),) for c in comparisons.shown]),
        unit_count=1 if same_unit else None,
        composed_unit=_composed(result.left_resolved_unit) if same_unit else None,
        dimensionless=_percent(result.left_resolved_unit) if same_unit else None,
        additive=_stated_additive(base.summary),
        ordinal=False,
    )


def _sum_of(base: _Shape, result: SumOfFacts) -> FrameFacts:
    sums = result.period_sums
    periods = (
        {s.time_period for s in sums.shown}
        if not base.columns and sums.complete and sums.count == base.summary.rows
        else None
    )
    return base.facts(
        periods=periods,
        timed=(
            None if periods is None else [((_TIME, period.time_period),) for period in sums.shown]
        ),
        unit_count=1,
        composed_unit=_composed(result.unit),
        dimensionless=_percent(result.unit),
        additive=_stated_additive(base.summary),
        ordinal=False,
    )


def _paired(base: _Shape, result: PairedFacts) -> FrameFacts:
    cells = result.cells.shown
    timed = _with_time([c.key for c in cells], [c.time_period for c in cells])
    counted = _cells(timed, rows=base.summary.rows)
    # A paired `sum_of` states its one unit; a paired `compare` each side's.
    if base.summary.verb == "compare":
        same_unit = result.left_resolved_unit == result.right_resolved_unit
        unit = result.left_resolved_unit
    else:
        same_unit, unit = True, result.unit
    return base.facts(
        cells=counted,
        periods=counted.get(_TIME),
        timed=timed,
        unit_count=1 if same_unit else None,
        composed_unit=_composed(unit) if same_unit else None,
        dimensionless=_percent(unit) if same_unit else None,
        additive=_stated_additive(base.summary),
        ordinal=False,
    )


def _share_of(base: _Shape, result: ShareOfFacts) -> FrameFacts:
    shares = result.period_shares.shown
    timed = _with_time([s.key for s in shares], [s.time_period for s in shares])
    cells = _cells(timed, rows=base.summary.rows)
    # The values are per cent, one unit with no composition.
    return base.facts(
        cells=cells,
        periods=cells.get(_TIME),
        timed=timed,
        unit_count=1,
        composed_unit=False,
        dimensionless=True,
        # Shares of a whole are not a measure to total or take a share of.
        additive=False,
        ordinal=False,
    )


def _quotient_of(base: _Shape, result: QuotientOfFacts) -> FrameFacts:
    quotients = result.period_quotients.shown
    timed = _with_time([q.key for q in quotients], [q.time_period for q in quotients])
    cells = _cells(timed, rows=base.summary.rows)
    return base.facts(
        cells=cells,
        periods=cells.get(_TIME),
        timed=timed,
        unit_count=1,
        composed_unit=_composed(result.unit),
        # A ratio of two measures is no share, yet the facts do not say it adds up.
        dimensionless=None,
        # A ratio of two measures does not add up across rows.
        additive=False,
        ordinal=False,
    )


def _join(base: _Shape, result: JoinFacts) -> FrameFacts:
    # The frame holds both sides' measures, so `stat_var_count` blocks the sums, and no
    # year or entity count is read from the summary, whose matched keys a digest caps.
    same_unit = result.left_resolved_unit == result.right_resolved_unit
    return base.facts(
        unit_count=1 if same_unit else None,
        composed_unit=_composed(result.left_resolved_unit) if same_unit else None,
        dimensionless=_percent(result.left_resolved_unit) if same_unit else None,
        # Both sides' measures sit in one frame, so no one statement covers them.
        additive=None,
        ordinal=False,
    )


def _filter(base: _Shape, result: FilterFacts) -> FrameFacts:
    units = result.units
    if units is None:
        return base.facts(
            unit_count=None,
            composed_unit=None,
            dimensionless=None,
            additive=_stated_additive(base.summary),
            ordinal=False,
        )
    if not units.complete:
        # A cut list states how many units there are, not what each one is.
        return base.facts(
            unit_count=units.count,
            composed_unit=None,
            dimensionless=None,
            additive=_stated_additive(base.summary),
            ordinal=False,
        )
    return base.facts(
        unit_count=units.count,
        composed_unit=any(_composed(unit) for unit in units.shown),
        dimensionless=bool(units.shown) and all(_percent(unit) for unit in units.shown),
        # A filter keeps the input's values.
        additive=_stated_additive(base.summary),
        ordinal=False,
    )


# `facets_uniform` is True for `aggregate`, `growth` and `rank`: dfo-apis'
# `_resolve_facets` (called from `narrow_and_resolve`) raises `FacetHeterogeneousError`
# when the narrowed slice holds more than one provenance or measurementMethod, and these
# verbs compute only from that slice. The two-sided verbs check each side apart, so their
# output can mix facets, and `filter` narrows nothing. Those stay None.

# Each verb's facts class and the function that reads its result frame.
_SHAPES: Mapping[type, Callable[[_Shape, Any], FrameFacts]] = {
    AggregateFacts: _aggregate,
    GrowthFacts: _growth,
    RankFacts: _rank,
    CompareFacts: _compare,
    SumOfFacts: _sum_of,
    PairedFacts: _paired,
    ShareOfFacts: _share_of,
    QuotientOfFacts: _quotient_of,
    JoinFacts: _join,
    FilterFacts: _filter,
}
