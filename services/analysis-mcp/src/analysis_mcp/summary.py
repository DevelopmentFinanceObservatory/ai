"""The facts of one verb call, as dfo-apis' analysis runner states them.

`POST /api/datasets/analysis` answers a computed tree with the `summary` of
its top step (`dfo_analysis_engine.calls.VerbCall.summary` in dfo-apis): the
verb, its canonical op-spec `parameters`, every `result.VerbResult` field,
the execution identity, the derived marker, and `result`, every field of the
engine's result dataclass but its frame, as JSON. A unit is its pin form
(`dfo_frame_grammar.grammar.unit_cell_to_json`), and join's matched keys are
their rows.

`VerbSummary.parse` reads that object into the typed facts `digest` renders
from. Each `*Facts` model names the result fields its digest reads, under the
engine dataclass's own field names, and ignores the rest, so a field the
engine adds reaches no digest until a renderer reads it. The exclusions and
the time the summary carries ignore added fields the same way, and the
parameters a digest reads (`*Parameters`) are checked as the facts are, so a
summary that lacks one is refused as an answer outside the contract.

A result's lists can number in the hundreds of thousands of entries, and a
digest shows at most `LIST_CAP` of each. Every facts model reduces its result
before any entry is read into a model (`reduce_summary`): each list holds the
entries the digest shows, beside the count of the whole list. A result dfo-apis
already reduced, stamped `LIST_CAP_STAMP` (`reduce_summary`), states those
counts, and a reduction keeps a stated count, so it reduces to itself and both
shapes give one digest. Entries ordered by a framework rule (canonical,
chronological) are chosen by magnitude (`capped`), ties to the earlier entry,
and kept in list order; ranks are kept in rank order (`RankFacts`).

A `compare` or `sum_of` with `on` gives its result in the paired form
(`dfo_analysis_engine.engine.paired.PairedResult`), which `PairedFacts` reads in
place of the verb's own facts, chosen by the `on` its parameters state.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Self, get_args

from common.materialisation import FrameRef
from dfo_analysis_engine.artifact import (
    Exclusion,
    ExclusionReason,
    ExclusionSide,
    Interval,
    Observation,
)
from dfo_analysis_engine.execution_identity import ExecutionIdentity
from dfo_frame_grammar.grammar import ComposedUnit, UnitCell, unit_cell_from_json
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainValidator,
    TypeAdapter,
    ValidationInfo,
    create_model,
    model_validator,
)

from analysis_mcp.result import StatVarsSummed, VerbResult

logger = logging.getLogger(__name__)

type KeyPairs = tuple[tuple[str, str], ...]
type KeyPeriods = tuple[KeyPairs, tuple[str, ...]]


def _unit(value: object) -> UnitCell | None:
    return unit_cell_from_json(value)


def _composed_unit(value: object) -> ComposedUnit:
    unit = unit_cell_from_json(value)
    if not isinstance(unit, ComposedUnit):
        raise ValueError(f"a composed unit is a {{numerator, denominator}} object, not {value!r}")
    return unit


# A unit cell read from its pin form.
Unit = Annotated[UnitCell | None, PlainValidator(_unit)]

# The most entries of one list a digest shows.
LIST_CAP = 20

# The most entries of a list of what a two-sided result leaves out a digest names.
NAMED_CAP = 5

# The stamp a reduced summary carries: the `LIST_CAP` its lists were cut to.
LIST_CAP_STAMP = "list_cap"


def capped[T](items: Sequence[T], *, magnitude: Callable[[T], float]) -> Sequence[T]:
    """Up to `LIST_CAP` entries of `items`, chosen by descending
    `abs(magnitude(entry))` rather than by position -- for a renderer whose
    order is not the caller's stated criterion, the largest-magnitude
    entries are the most likely to be what a model needs from a truncated
    digest. Ties go to the earlier entry.

    Kept entries are returned in `items`' own original order, not sorted by
    magnitude, so the shown block still reads in the order its verb
    promises.
    """
    if len(items) <= LIST_CAP:
        return items
    kept_positions = sorted(
        sorted(range(len(items)), key=lambda i: abs(magnitude(items[i])), reverse=True)[:LIST_CAP]
    )
    return [items[i] for i in kept_positions]


def preview_counts(sizes: Sequence[int], cap: int) -> list[int]:
    """How many of each partition's `sizes` entries a preview of `cap` lines shows:
    each partition's first entry in order while the cap allows, then each one's
    next, and so on, so every rank depth is shown across partitions before the
    next."""
    counts = [0] * len(sizes)
    left = cap
    while left:
        grown = False
        for index, size in enumerate(sizes):
            if left and counts[index] < size:
                counts[index] += 1
                left -= 1
                grown = True
        if not grown:
            break
    return counts


_DECLARED_REASONS = frozenset(get_args(ExclusionReason))
_DECLARED_SIDES = frozenset({None, *get_args(ExclusionSide)})


class _Facts(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class SummaryExclusion(Exclusion):
    """An `Exclusion` as a summary states it, ignoring fields dfo-apis adds. Its
    `reason` and `side` are open: dfo-apis owns that vocabulary, so a reason or side
    `Exclusion` does not list parses as its text, and a digest names it as written."""

    model_config = ConfigDict(extra="ignore")

    reason: str
    side: str | None = None

    def declared(self) -> bool:
        """Whether `Exclusion`, the tools' declared output, holds this reason and side."""
        return self.reason in _DECLARED_REASONS and self.side in _DECLARED_SIDES


class SummaryObservation(Observation):
    """An `Observation` as a summary states it, ignoring fields dfo-apis adds."""

    model_config = ConfigDict(extra="ignore")


class SummaryInterval(Interval):
    """An `Interval` as a summary states it, ignoring fields dfo-apis adds."""

    model_config = ConfigDict(extra="ignore")


SummaryTime = Annotated[SummaryObservation | SummaryInterval, Field(discriminator="kind")]


class PooledParties(_Facts):
    role: str
    count: int
    total_count: int
    periods: int
    private_count: int | None = None
    private_total_count: int | None = None
    private_value: float | None = None


class GroupSummary(_Facts):
    group_key: KeyPairs
    value: float
    row_count: int
    time_period_min: str
    time_period_max: str
    value_period: str | None = None


class AggregateFacts(_Facts):
    resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    realised_coverage_fraction: float
    skipped_cell_count: int
    expected_cell_count: int
    present_cell_count: int
    group_summaries: tuple[GroupSummary, ...]
    group_summary_count: int = Field(default=0, ge=0)
    period_label: str | None = None
    pooled_parties: tuple[PooledParties, ...] = ()

    @model_validator(mode="after")
    def _reduce(self, info: ValidationInfo) -> Self:
        return _reduced(self, info)


class EntityGrowth(_Facts):
    entity_key: KeyPairs
    value_start: float
    value_end: float
    growth_rate: float


class GrowthFacts(_Facts):
    resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    entity_growths: tuple[EntityGrowth, ...]
    entity_growth_count: int = Field(default=0, ge=0)
    change: Literal["relative", "absolute"]

    @model_validator(mode="after")
    def _reduce(self, info: ValidationInfo) -> Self:
        return _reduced(self, info)


class EntityRank(_Facts):
    entity_key: KeyPairs
    value: float
    rank: int
    row_count: int
    coverage_fraction: float
    time_period: str


class RankPartition(_Facts):
    """A partition of a rank block: its key and how many entries it ranks."""

    key: KeyPairs
    count: int = Field(ge=0)


class RankBlock(_Facts):
    """One block of a rank digest: one period's ranks when ranked per period
    (`time_period`), else every rank within the limit. `count` is the ranks it
    holds. Partitioned, `partitions` are those it shows, with their sizes, and
    `omitted_partitions` the first `LIST_CAP` of the `omitted_partition_count`
    it does not."""

    time_period: str | None = None
    count: int = Field(ge=0)
    partition_count: int = Field(default=0, ge=0)
    partitions: tuple[RankPartition, ...] = ()
    omitted_partitions: tuple[RankPartition, ...] = ()
    omitted_partition_count: int = Field(default=0, ge=0)


class RankFacts(_Facts):
    """Reduced, `entity_ranks` holds the ranks the digest shows, `entity_rank_count`
    counts every ranked entry and `kept_rank_count` those within `limit`, and
    `rank_blocks` states each block. A reduction needs the call's `partition_by`, so
    a summary is reduced when it is parsed (`VerbSummary.parse`), and facts built
    without it are reduced when rendered (`reduced_rank`)."""

    resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    aggregation: str | None = None
    window_start: str | None = None
    window_end: str | None = None
    periods_in_window: tuple[str, ...]
    overall_coverage_fraction: float
    entity_ranks: tuple[EntityRank, ...]
    per_period: bool
    limit: int | None = None
    private_parties: KeyPairs = ()
    entity_rank_count: int | None = Field(default=None, ge=0)
    kept_rank_count: int | None = Field(default=None, ge=0)
    rank_blocks: tuple[RankBlock, ...] | None = None

    @model_validator(mode="after")
    def _reduce(self, info: ValidationInfo) -> Self:
        return _reduced(self, info)


def reduced_rank(result: RankFacts, *, partition_by: Sequence[str]) -> RankFacts:
    """`result` reduced for a call ranked within `partition_by`, or `result` when it
    is reduced already.

    Raises:
        ValueError: `result`'s blocks do not fit a call ranked within `partition_by`.
    """
    if result.rank_blocks is None:
        result = _applied(result, _rank_cut(result, partition_by=partition_by))
    _check_blocks(result, partition_by=partition_by)
    return result


class PeriodComparison(_Facts):
    time_period: str
    left_value: float
    right_value: float
    delta: float


class CompareFacts(_Facts):
    stat_var: str
    left_stat_vars: tuple[str, ...]
    right_stat_vars: tuple[str, ...]
    left_entities: dict[str, str]
    right_entities: dict[str, str]
    left_resolved_unit: Unit = None
    right_resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    left_periods: tuple[str, ...]
    right_periods: tuple[str, ...]
    intersected_periods: tuple[str, ...]
    left_coverage_fraction: float
    right_coverage_fraction: float
    period_comparisons: tuple[PeriodComparison, ...]
    period_comparison_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _reduce(self, info: ValidationInfo) -> Self:
        return _reduced(self, info)


class PeriodSum(_Facts):
    time_period: str
    left_value: float
    right_value: float
    value: float


class PeriodLeftOut(_Facts):
    time_period: str
    side: Literal["left", "right"]
    value: float


class SumOfFacts(_Facts):
    stat_var: str
    left_stat_vars: tuple[str, ...]
    right_stat_vars: tuple[str, ...]
    unit: Unit = None
    warnings: tuple[str, ...] = ()
    left_periods: tuple[str, ...]
    right_periods: tuple[str, ...]
    intersected_periods: tuple[str, ...]
    left_coverage_fraction: float
    right_coverage_fraction: float
    period_sums: tuple[PeriodSum, ...]
    period_sum_count: int = Field(default=0, ge=0)
    left_out: tuple[PeriodLeftOut, ...] = ()
    left_out_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _reduce(self, info: ValidationInfo) -> Self:
        return _reduced(self, info)


def _shown(data: object, *, entries: str, count: str, magnitude: Callable[[Any], float]) -> object:
    """`data`, a facts object as JSON, with its list `entries` cut to the entries a
    digest shows (`capped`) and `count` set to the length of the whole list."""
    if not isinstance(data, Mapping) or not isinstance(listed := data.get(entries), list):
        return data
    try:
        shown = capped(listed, magnitude=magnitude)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"an entry of {entries} has no number to order it by") from exc
    return {**data, entries: list(shown), count: len(listed)}


class PairedCell(_Facts):
    """One paired member and period: both sides' values and the result's, `key`
    naming the member as the call's `data` side names it."""

    key: KeyPairs
    time_period: str
    left_value: float
    right_value: float
    value: float


class PairedFacts(_Facts):
    """A `compare` or `sum_of` paired member by member with `on`. `value` is right
    minus left for a `compare` and left plus right for a `sum_of`. Each member a side
    holds and the other lacks is under that side's own column names; every other
    key is under the names of the `data_side`.

    `cells` holds the cells a digest shows, the largest by magnitude (`capped`),
    chosen from the summary's JSON before any is read into a model. `cell_count`
    counts every cell, and `member_count` every paired member, those sharing no
    period included. `left_entities` and `right_entities` are the entity columns
    each side was narrowed to, as `CompareFacts` states them.

    dfo-apis refuses a pairing in which no member shares a period
    (`ComparisonPeriodsDisjointError`), so a result holds at least one cell and
    one period on each side and in common. One that holds none, or states
    `cells` as anything but a list of keyed cells, does not parse.
    """

    stat_var: str
    data_side: Literal["left", "right"]
    left_stat_vars: tuple[str, ...]
    right_stat_vars: tuple[str, ...]
    left_entities: dict[str, str]
    right_entities: dict[str, str]
    unit: Unit = None
    left_resolved_unit: Unit = None
    right_resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    left_periods: tuple[str, ...] = Field(min_length=1)
    right_periods: tuple[str, ...] = Field(min_length=1)
    intersected_periods: tuple[str, ...] = Field(min_length=1)
    left_coverage_fraction: float
    right_coverage_fraction: float
    cells: tuple[PairedCell, ...] = Field(min_length=1)
    cell_count: int = Field(ge=0)
    member_count: int = Field(ge=0)
    left_unmatched_keys: tuple[KeyPairs, ...] = ()
    right_unmatched_keys: tuple[KeyPairs, ...] = ()
    keys_without_shared_period: tuple[KeyPairs, ...] = ()
    left_only_periods: tuple[KeyPeriods, ...] = ()
    right_only_periods: tuple[KeyPeriods, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _shown_cells(cls, data: object) -> object:
        if not isinstance(data, Mapping):
            return data
        cells = data.get("cells")
        keys = [
            repr(cell.get("key"))
            for cell in (cells if isinstance(cells, list) else ())
            if isinstance(cell, Mapping) and "key" in cell
        ]
        if not isinstance(cells, list) or len(keys) != len(cells):
            raise ValueError("a paired result states its cells as a list of keyed cells")
        # Every paired member: those with a cell, and those sharing no period.
        members = set(keys)
        unshared = data.get("keys_without_shared_period")
        unshared_count = len(unshared) if isinstance(unshared, list) else 0
        data = {**data, "member_count": len(members) + unshared_count}
        return _shown(
            data, entries="cells", count="cell_count", magnitude=lambda cell: abs(cell["value"])
        )


class PeriodShare(_Facts):
    time_period: str
    numerator_value: float
    denominator_value: float
    percent: float
    key: KeyPairs = ()


class _TwoSidedFacts(_Facts):
    """The fields `share_of` and `quotient_of` digests read alike. Each list of
    what the result leaves out holds its first `NAMED_CAP` entries beside its
    count; a side's one-sided (key, periods) pairs hold only the periods the
    other side reports under some key, and only the keys left with one."""

    stat_var: str
    numerator_stat_var: str
    denominator_stat_var: str
    numerator_resolved_unit: Unit = None
    denominator_resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    numerator_periods: tuple[str, ...]
    denominator_periods: tuple[str, ...]
    matched_periods: tuple[str, ...]
    numerator_coverage_fraction: float
    denominator_coverage_fraction: float
    unmatched_keys: tuple[KeyPairs, ...] = ()
    unmatched_key_count: int = Field(default=0, ge=0)
    keys_without_shared_period: tuple[KeyPairs, ...] = ()
    key_without_shared_period_count: int = Field(default=0, ge=0)
    numerator_only_periods: tuple[KeyPeriods, ...] = ()
    numerator_only_key_count: int = Field(default=0, ge=0)
    denominator_only_periods: tuple[KeyPeriods, ...] = ()
    denominator_only_key_count: int = Field(default=0, ge=0)
    key_count: int = Field(default=0, ge=0)
    numerator_pooled: tuple[PooledParties, ...] = ()
    denominator_pooled: tuple[PooledParties, ...] = ()


class ShareOfFacts(_TwoSidedFacts):
    """Keyed, `period_shares` holds every share of the keys the digest shows; un-keyed,
    the shares it shows, and `first_share` and `latest_share` the first and the
    latest of all."""

    period_shares: tuple[PeriodShare, ...]
    period_share_count: int = Field(default=0, ge=0)
    first_share: PeriodShare | None = None
    latest_share: PeriodShare | None = None

    @model_validator(mode="after")
    def _reduce(self, info: ValidationInfo) -> Self:
        return _reduced(self, info)


class PeriodQuotient(_Facts):
    time_period: str
    numerator_value: float
    denominator_value: float
    quotient: float
    key: KeyPairs = ()


class ZeroDenominatorCell(_Facts):
    time_period: str
    numerator_value: float
    key: KeyPairs = ()


class QuotientOfFacts(_TwoSidedFacts):
    """The matched cells whose denominator sums to zero are stated as their count
    (`zero_denominator_cell_count`) and their periods, the first `NAMED_CAP` sorted
    (`zero_denominator_periods`) beside how many there are, and
    `zero_denominator_cells` is empty."""

    unit: Annotated[ComposedUnit, PlainValidator(_composed_unit)]
    period_quotients: tuple[PeriodQuotient, ...]
    zero_denominator_cells: tuple[ZeroDenominatorCell, ...] = ()
    period_quotient_count: int = Field(default=0, ge=0)
    keys_with_zero_denominator: tuple[KeyPairs, ...] = ()
    key_with_zero_denominator_count: int = Field(default=0, ge=0)
    zero_denominator_cell_count: int = Field(default=0, ge=0)
    zero_denominator_periods: tuple[str, ...] = ()
    zero_denominator_period_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _reduce(self, info: ValidationInfo) -> Self:
        return _reduced(self, info)


class MatchedKey(_Facts):
    key: KeyPairs
    time_period: str
    left_value: float
    right_value: float


class JoinFacts(_Facts):
    """`matched_keys` holds the keys a digest shows, and `matched_key_count` counts
    every matched key."""

    left_resolved_unit: Unit = None
    right_resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    join_keys: tuple[str, ...]
    right_key_columns: tuple[str, ...]
    matched_keys: tuple[MatchedKey, ...]
    matched_key_count: int = Field(default=0, ge=0)
    left_dropped_key_count: int
    right_dropped_key_count: int

    @model_validator(mode="after")
    def _reduce(self, info: ValidationInfo) -> Self:
        return _reduced(self, info)


class FilterRowSummary(_Facts):
    row_key: KeyPairs
    value: float
    unit: Unit = None


class FilterFacts(_Facts):
    """`kept_row_summaries` holds the rows a digest shows, and
    `kept_row_summary_count` counts every kept row's summary."""

    total_row_count: int
    kept_row_count: int
    dropped_row_count: int
    kept_row_summaries: tuple[FilterRowSummary, ...]
    kept_row_summary_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _reduce(self, info: ValidationInfo) -> Self:
        return _reduced(self, info)


type ResultFacts = (
    AggregateFacts
    | GrowthFacts
    | RankFacts
    | CompareFacts
    | SumOfFacts
    | PairedFacts
    | ShareOfFacts
    | QuotientOfFacts
    | JoinFacts
    | FilterFacts
)


# The reduction. A result is validated into its facts model first, so its lists,
# entries and defaults are the model's. A full result, stamped with no `LIST_CAP`,
# is then cut (`_Cut`): each list that grows with rows or keys to the entries a
# digest shows, with the count of the whole list beside it. A stamped result states
# those counts already, and is checked (`_check_stated`) and kept as stated.

# The validation context keys: the call's `partition_by`, the summary's
# `LIST_CAP_STAMP`, and whether to keep a full result uncut.
_PARTITION_BY = "partition_by"
_STAMP = "stamp"
_FULL = "full"


@dataclass(frozen=True, kw_only=True)
class _Cut:
    """How a reduction cuts one validated result.

    `kept` holds the positions kept of each list, in list order. `pairs` holds,
    for each one-sided pairs list, the position of each pair kept and the periods
    kept of it. `picked` names, for a field holding one entry of a list, the list
    and the position. `dropped` are the lists emptied, and `stated` the counts and
    other facts the reduction states, as JSON."""

    kept: Mapping[str, Sequence[int]] = field(default_factory=dict)
    pairs: Mapping[str, Sequence[tuple[int, Sequence[str]]]] = field(default_factory=dict)
    picked: Mapping[str, tuple[str, int]] = field(default_factory=dict)
    dropped: tuple[str, ...] = ()
    stated: Mapping[str, Any] = field(default_factory=dict)


def _by_magnitude[T](items: Sequence[T], magnitude: Callable[[T], float]) -> list[int]:
    """The positions of the entries of `items` a digest shows (`capped`)."""
    return list(capped(range(len(items)), magnitude=lambda i: magnitude(items[i])))


def _head(name: str, items: Sequence[object], count: str, cap: int) -> _Cut:
    return _Cut(kept={name: range(min(cap, len(items)))}, stated={count: len(items)})


def _merged(*cuts: _Cut) -> _Cut:
    return _Cut(
        kept={name: kept for cut in cuts for name, kept in cut.kept.items()},
        pairs={name: pairs for cut in cuts for name, pairs in cut.pairs.items()},
        picked={name: picked for cut in cuts for name, picked in cut.picked.items()},
        dropped=tuple(name for cut in cuts for name in cut.dropped),
        stated={name: value for cut in cuts for name, value in cut.stated.items()},
    )


def _magnitude_cut(name: str, items: Sequence[Any], count: str, magnitude: Callable) -> _Cut:
    return _Cut(kept={name: _by_magnitude(items, magnitude)}, stated={count: len(items)})


def _aggregate_cut(facts: AggregateFacts) -> _Cut:
    return _magnitude_cut(
        "group_summaries", facts.group_summaries, "group_summary_count", lambda e: e.value
    )


def _growth_cut(facts: GrowthFacts) -> _Cut:
    return _magnitude_cut(
        "entity_growths", facts.entity_growths, "entity_growth_count", lambda e: e.growth_rate
    )


def _compare_cut(facts: CompareFacts) -> _Cut:
    return _magnitude_cut(
        "period_comparisons",
        facts.period_comparisons,
        "period_comparison_count",
        lambda e: e.delta,
    )


def _sum_of_cut(facts: SumOfFacts) -> _Cut:
    return _merged(
        _magnitude_cut("period_sums", facts.period_sums, "period_sum_count", lambda e: e.value),
        _head("left_out", facts.left_out, "left_out_count", LIST_CAP),
    )


def _join_cut(facts: JoinFacts) -> _Cut:
    return _magnitude_cut(
        "matched_keys",
        facts.matched_keys,
        "matched_key_count",
        lambda e: max(abs(e.left_value), abs(e.right_value)),
    )


def _filter_cut(facts: FilterFacts) -> _Cut:
    return _magnitude_cut(
        "kept_row_summaries", facts.kept_row_summaries, "kept_row_summary_count", lambda e: e.value
    )


def _one_sided_cut(
    name: str, pairs: Sequence[KeyPeriods], count: str, reported: Sequence[str]
) -> _Cut:
    """The pairs of `name`, each (key, periods) one side alone reports under a key,
    cut to the periods the other side `reported` under some key, those left with none
    dropped, then to the first `NAMED_CAP`."""
    other = set(reported)
    kept = [
        (position, shown)
        for position, (_, periods) in enumerate(pairs)
        if (shown := [period for period in periods if period in other])
    ]
    return _Cut(pairs={name: kept[:NAMED_CAP]}, stated={count: len(kept)})


def _two_sided_cut(facts: ShareOfFacts | QuotientOfFacts, entries: Sequence[Any]) -> _Cut:
    """The lists of what `share_of` and `quotient_of` leave out, and the key count of
    `entries`, the result's shares or quotients."""
    return _merged(
        _head("unmatched_keys", facts.unmatched_keys, "unmatched_key_count", NAMED_CAP),
        _head(
            "keys_without_shared_period",
            facts.keys_without_shared_period,
            "key_without_shared_period_count",
            NAMED_CAP,
        ),
        _one_sided_cut(
            "numerator_only_periods",
            facts.numerator_only_periods,
            "numerator_only_key_count",
            facts.denominator_periods,
        ),
        _one_sided_cut(
            "denominator_only_periods",
            facts.denominator_only_periods,
            "denominator_only_key_count",
            facts.numerator_periods,
        ),
        _Cut(stated={"key_count": len({entry.key for entry in entries})}),
    )


def _share_of_cut(facts: ShareOfFacts) -> _Cut:
    """Keyed, the shares of the `LIST_CAP` keys whose largest share is largest, every
    period of each; un-keyed, the `LIST_CAP` largest shares, with the first and the
    latest share beside them."""
    shares = facts.period_shares
    two_sided = _two_sided_cut(facts, shares)
    counted = _Cut(stated={"period_share_count": len(shares)})
    if any(share.key for share in shares):
        largest: dict[KeyPairs, float] = {}
        for share in shares:
            largest[share.key] = max(largest.get(share.key, 0.0), abs(share.percent))
        shown = set(capped(list(largest), magnitude=largest.__getitem__))
        kept = [position for position, share in enumerate(shares) if share.key in shown]
        return _merged(two_sided, counted, _Cut(kept={"period_shares": kept}))
    picked = (
        {"first_share": ("period_shares", 0), "latest_share": ("period_shares", len(shares) - 1)}
        if shares
        else {}
    )
    return _merged(
        two_sided,
        counted,
        _Cut(kept={"period_shares": _by_magnitude(shares, lambda s: s.percent)}, picked=picked),
    )


def _quotient_of_cut(facts: QuotientOfFacts) -> _Cut:
    """The `LIST_CAP` largest quotients over every (key, period), and the zero-denominator
    cells as their count and the first `NAMED_CAP` of their sorted periods."""
    quotients = facts.period_quotients
    periods = sorted({cell.time_period for cell in facts.zero_denominator_cells})
    return _merged(
        _two_sided_cut(facts, quotients),
        _magnitude_cut(
            "period_quotients", quotients, "period_quotient_count", lambda e: e.quotient
        ),
        _head(
            "keys_with_zero_denominator",
            facts.keys_with_zero_denominator,
            "key_with_zero_denominator_count",
            NAMED_CAP,
        ),
        _Cut(
            dropped=("zero_denominator_cells",),
            stated={
                "zero_denominator_cell_count": len(facts.zero_denominator_cells),
                "zero_denominator_periods": periods[:NAMED_CAP],
                "zero_denominator_period_count": len(periods),
            },
        ),
    )


def _key_json(key: KeyPairs) -> list[list[str]]:
    return [list(pair) for pair in key]


def _rank_block(
    ranks: Sequence[tuple[int, EntityRank]], *, period: str | None, partition_by: Sequence[str]
) -> tuple[dict[str, Any], list[int], set[tuple[str, str]]]:
    """One rank block's facts as JSON, the positions of the entries it shows, and the
    key pairs its omitted partitions name. Unpartitioned, a block shows its first
    `LIST_CAP` entries; partitioned, the entries `preview_counts` shares across
    partitions, and names the first `LIST_CAP` partitions it omits."""
    block: dict[str, Any] = {"time_period": period, "count": len(ranks)}
    if not partition_by:
        return block, [position for position, _ in ranks[:LIST_CAP]], set()
    within = frozenset(partition_by)
    groups: dict[KeyPairs, list[int]] = {}
    for position, rank in ranks:
        key = tuple(pair for pair in rank.entity_key if pair[0] in within)
        groups.setdefault(key, []).append(position)
    counts = preview_counts([len(group) for group in groups.values()], LIST_CAP)
    shown: list[int] = []
    partitions: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    named: set[tuple[str, str]] = set()
    for (key, group), count in zip(groups.items(), counts, strict=True):
        if count:
            shown.extend(group[:count])
            partitions.append({"key": _key_json(key), "count": len(group)})
        else:
            if len(omitted) < LIST_CAP:
                named.update(key)
            omitted.append({"key": _key_json(key), "count": len(group)})
    block |= {
        "partition_count": len(groups),
        "partitions": partitions,
        "omitted_partitions": omitted[:LIST_CAP],
        "omitted_partition_count": len(omitted),
    }
    return block, shown, named


def _rank_cut(facts: RankFacts, *, partition_by: Sequence[str]) -> _Cut:
    """The ranks within `limit`, one block per period when ranked per period and one
    block otherwise (`_rank_block`), the entries the blocks show kept in list order,
    and the private parties among the pairs they name."""
    ranks = facts.entity_ranks
    kept = [
        (position, rank)
        for position, rank in enumerate(ranks)
        if facts.limit is None or rank.rank <= facts.limit
    ]
    # Ranked overall, one block holds every rank within the limit, if none.
    by_period: dict[str | None, list[tuple[int, EntityRank]]] = (
        {} if facts.per_period else {None: []}
    )
    for position, rank in kept:
        by_period.setdefault(rank.time_period if facts.per_period else None, []).append(
            (position, rank)
        )
    blocks: list[dict[str, Any]] = []
    shown: set[int] = set()
    named: set[tuple[str, str]] = set()
    for period, entries in by_period.items():
        block, positions, omitted = _rank_block(entries, period=period, partition_by=partition_by)
        blocks.append(block)
        shown.update(positions)
        named |= omitted
    named |= {pair for position in shown for pair in ranks[position].entity_key}
    return _Cut(
        kept={
            "entity_ranks": sorted(shown),
            "private_parties": [
                position for position, party in enumerate(facts.private_parties) if party in named
            ],
        },
        stated={
            "entity_rank_count": len(ranks),
            "kept_rank_count": len(kept),
            "rank_blocks": blocks,
        },
    )


_CUTS: Mapping[type[_Facts], Callable[[Any], _Cut]] = {
    AggregateFacts: _aggregate_cut,
    GrowthFacts: _growth_cut,
    CompareFacts: _compare_cut,
    SumOfFacts: _sum_of_cut,
    ShareOfFacts: _share_of_cut,
    QuotientOfFacts: _quotient_of_cut,
    JoinFacts: _join_cut,
    FilterFacts: _filter_cut,
}


def _cut(facts: _Facts, *, partition_by: Sequence[str]) -> _Cut:
    if isinstance(facts, RankFacts):
        return _rank_cut(facts, partition_by=partition_by)
    return _CUTS[type(facts)](facts)


_FIELD_ADAPTERS: dict[tuple[type[_Facts], str], TypeAdapter[Any]] = {}


def _field_value(facts: _Facts, name: str, value: object) -> object:
    """`value`, stated as JSON, read as `facts`' field `name`."""
    key = (type(facts), name)
    if key not in _FIELD_ADAPTERS:
        _FIELD_ADAPTERS[key] = TypeAdapter(type(facts).model_fields[name].annotation)
    return _FIELD_ADAPTERS[key].validate_python(value)


def _applied[F: _Facts](facts: F, cut: _Cut) -> F:
    """`facts` cut by `cut`."""
    update: dict[str, object] = {
        name: tuple(getattr(facts, name)[position] for position in kept)
        for name, kept in cut.kept.items()
    }
    for name, pairs in cut.pairs.items():
        listed = getattr(facts, name)
        update[name] = tuple((listed[position][0], tuple(shown)) for position, shown in pairs)
    for name, (listed, position) in cut.picked.items():
        update[name] = getattr(facts, listed)[position]
    update |= dict.fromkeys(cut.dropped, ())
    update |= {name: _field_value(facts, name, value) for name, value in cut.stated.items()}
    return facts.model_copy(update=update)


def _applied_json(result: Mapping[str, Any], cut: _Cut) -> dict[str, Any]:
    """`result`, the JSON a facts model was validated from, cut by `cut`: each entry
    kept as stated."""
    reduced = {name: value for name, value in result.items() if name not in cut.dropped}
    for name, kept in cut.kept.items():
        listed = result.get(name, ())
        reduced[name] = [listed[position] for position in kept]
    for name, pairs in cut.pairs.items():
        listed = result.get(name, ())
        reduced[name] = [[listed[position][0], list(shown)] for position, shown in pairs]
    for name, (listed, position) in cut.picked.items():
        reduced[name] = result[listed][position]
    return reduced | dict(cut.stated)


# The lists a stamped result states with their counts: each list, its count, and the
# most entries it holds. A keyed share_of caps its keys and a rank result its blocks.
_STATED: Mapping[type[_Facts], tuple[tuple[str, str, int | None], ...]] = {
    AggregateFacts: (("group_summaries", "group_summary_count", LIST_CAP),),
    GrowthFacts: (("entity_growths", "entity_growth_count", LIST_CAP),),
    CompareFacts: (("period_comparisons", "period_comparison_count", LIST_CAP),),
    SumOfFacts: (
        ("period_sums", "period_sum_count", LIST_CAP),
        ("left_out", "left_out_count", LIST_CAP),
    ),
    JoinFacts: (("matched_keys", "matched_key_count", LIST_CAP),),
    FilterFacts: (("kept_row_summaries", "kept_row_summary_count", LIST_CAP),),
    RankFacts: (("entity_ranks", "kept_rank_count", None),),
}
_TWO_SIDED_STATED: tuple[tuple[str, str, int | None], ...] = (
    ("unmatched_keys", "unmatched_key_count", NAMED_CAP),
    ("keys_without_shared_period", "key_without_shared_period_count", NAMED_CAP),
    ("numerator_only_periods", "numerator_only_key_count", NAMED_CAP),
    ("denominator_only_periods", "denominator_only_key_count", NAMED_CAP),
)
_SHARE_OF_STATED = (*_TWO_SIDED_STATED, ("period_shares", "period_share_count", None))
_QUOTIENT_OF_STATED = (
    *_TWO_SIDED_STATED,
    ("period_quotients", "period_quotient_count", LIST_CAP),
    ("keys_with_zero_denominator", "key_with_zero_denominator_count", NAMED_CAP),
    ("zero_denominator_periods", "zero_denominator_period_count", NAMED_CAP),
)


def _stated_lists(facts: _Facts) -> tuple[tuple[str, str, int | None], ...]:
    if isinstance(facts, ShareOfFacts):
        return _SHARE_OF_STATED
    if isinstance(facts, QuotientOfFacts):
        return _QUOTIENT_OF_STATED
    return _STATED[type(facts)]


def _require(facts: _Facts, *names: str) -> None:
    missing = [name for name in names if name not in facts.model_fields_set]
    if missing:
        raise ValueError(f"a summary stamped {LIST_CAP_STAMP} states no {', '.join(missing)}")


def _check_stated(facts: _Facts, stamp: object) -> None:
    """Refuse a stamped result unless it was cut to `LIST_CAP`, states every count
    and block, and holds no more entries than it counts or a digest shows."""
    if stamp != LIST_CAP:
        raise ValueError(f"the summary's {LIST_CAP_STAMP} is {stamp!r}, not {LIST_CAP}")
    for name, count, cap in _stated_lists(facts):
        _require(facts, count)
        held = len(getattr(facts, name))
        stated = getattr(facts, count)
        if stated is None or held > stated:
            raise ValueError(f"{name} holds {held} entries and {count} states {stated}")
        if cap is not None and held > cap:
            raise ValueError(f"{name} holds {held} entries, more than {cap}")
    if isinstance(facts, ShareOfFacts | QuotientOfFacts):
        entries = facts.period_shares if isinstance(facts, ShareOfFacts) else facts.period_quotients
        _require(facts, "key_count")
        if len({entry.key for entry in entries}) > min(facts.key_count, LIST_CAP):
            raise ValueError("the shares or quotients hold more keys than are stated or shown")
    if isinstance(facts, ShareOfFacts) and facts.period_shares:
        keyed = any(share.key for share in facts.period_shares)
        if not keyed and len(facts.period_shares) > LIST_CAP:
            raise ValueError(f"period_shares holds more than {LIST_CAP} un-keyed shares")
        if not keyed and (facts.first_share is None or facts.latest_share is None):
            raise ValueError("an un-keyed share_of states no first_share or latest_share")
    if isinstance(facts, QuotientOfFacts):
        _require(facts, "zero_denominator_cell_count")
        if facts.zero_denominator_cells:
            raise ValueError("a stamped quotient_of holds zero_denominator_cells")
    if isinstance(facts, RankFacts):
        if facts.rank_blocks is None or facts.entity_rank_count is None:
            raise ValueError("a stamped rank states no rank_blocks or entity_rank_count")
        if facts.kept_rank_count is not None and facts.kept_rank_count > facts.entity_rank_count:
            raise ValueError("kept_rank_count is more than entity_rank_count")
        if len(facts.entity_ranks) > LIST_CAP * len(facts.rank_blocks):
            raise ValueError(f"entity_ranks holds more than {LIST_CAP} entries a block")


def _check_blocks(facts: RankFacts, *, partition_by: Sequence[str] | None) -> None:
    """Refuse rank blocks the digest cannot render: other than one block for a
    ranking overall, or blocks that state partitions for a call ranked within none,
    or none for a call ranked within some. `partition_by` is `None` when unknown."""
    blocks = facts.rank_blocks
    if blocks is None:
        return
    if not facts.per_period and len(blocks) != 1:
        raise ValueError(f"a ranking overall states {len(blocks)} rank blocks, not 1")
    if partition_by is None:
        return
    for block in blocks:
        stated = bool(block.partitions or block.omitted_partitions)
        if partition_by and block.count and not stated:
            raise ValueError("a rank block of a partitioned call states no partitions")
        if not partition_by and stated:
            raise ValueError("a rank block of a call with no partition_by states partitions")


def _reduced[F: _Facts](facts: F, info: ValidationInfo) -> F:
    """`facts` as a facts model holds them: a stamped result checked and kept as
    stated, else the full result cut, unless the context asks for it whole. A rank
    result is cut only when the context names the call's `partition_by`."""
    context = info.context or {}
    partition_by = context.get(_PARTITION_BY)
    if context.get(_STAMP) is not None:
        _check_stated(facts, context[_STAMP])
    elif not context.get(_FULL) and not (isinstance(facts, RankFacts) and partition_by is None):
        facts = _applied(facts, _cut(facts, partition_by=partition_by or ()))
    if isinstance(facts, RankFacts):
        _check_blocks(facts, partition_by=partition_by)
    return facts


def _partition_by(summary: Mapping[str, Any]) -> tuple[str, ...]:
    parameters = summary.get("parameters")
    if not isinstance(parameters, Mapping):
        return ()
    partition_by = parameters.get("partition_by", ())
    return tuple(partition_by) if isinstance(partition_by, list | tuple) else ()


def _validated_call(summary: Mapping[str, Any], *, full: bool) -> _Call:
    """`summary`'s result and parameters checked against its verb's facts and
    parameters, with the result reduced unless `full`.

    Raises:
        pydantic.ValidationError: They do not fit.
        KeyError: `summary` names a verb with no facts model.
    """
    verb = str(summary.get("verb"))
    if verb not in _CALL_BY_VERB:
        raise KeyError(verb)
    parameters = summary.get("parameters", {})
    paired = verb in _PAIRED_VERBS and isinstance(parameters, Mapping) and parameters.get("on")
    return (_PAIRED_CALL if paired else _CALL_BY_VERB[verb]).model_validate(
        {"result": summary.get("result"), "parameters": parameters},
        context={
            _PARTITION_BY: _partition_by(summary),
            _STAMP: summary.get(LIST_CAP_STAMP),
            _FULL: full,
        },
    )


def reduce_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """`summary`, a verb call's summary as JSON, with every list of its result a
    digest caps cut to the entries it shows, the count of the whole list beside it,
    and stamped with `LIST_CAP` under `LIST_CAP_STAMP`: the bounded summary dfo-apis
    states. A stamped summary is checked and given back as stated.

    Raises:
        pydantic.ValidationError: The summary does not fit its verb's facts, or a
            stamped one does not state its counts.
        KeyError: `summary` names a verb with no facts model.
    """
    call = _validated_call(summary, full=True)
    if summary.get(LIST_CAP_STAMP) is not None:
        return dict(summary)
    cut = _cut(call.result, partition_by=_partition_by(summary))
    return {
        **summary,
        "result": _applied_json(summary["result"], cut),
        LIST_CAP_STAMP: LIST_CAP,
    }


class AggregateParameters(_Facts):
    aggregation: str
    group_by: tuple[str, ...] = ()


class GrowthParameters(_Facts):
    window_start: str
    window_end: str
    entity_by: tuple[str, ...] = ()


class RankParameters(_Facts):
    rank_by: tuple[str, ...] = ()
    partition_by: tuple[str, ...] = ()


class FilterParameters(_Facts):
    predicates: tuple[Any, ...] = ()


class _NoParameters(_Facts):
    pass


# The canonical op-spec parameters a verb's digest reads.
_PARAMETERS_BY_VERB: Mapping[str, type[_Facts]] = {
    "aggregate": AggregateParameters,
    "growth": GrowthParameters,
    "rank": RankParameters,
    "filter": FilterParameters,
}

FACTS_BY_VERB: Mapping[str, type[ResultFacts]] = {
    "aggregate": AggregateFacts,
    "growth": GrowthFacts,
    "rank": RankFacts,
    "compare": CompareFacts,
    "sum_of": SumOfFacts,
    "share_of": ShareOfFacts,
    "quotient_of": QuotientOfFacts,
    "join": JoinFacts,
    "filter": FilterFacts,
}


class _Call(_Facts):
    """The part of a summary checked against its verb's facts and parameters, so a
    field error is placed under `result` or `parameters`."""

    result: Any
    parameters: Any


_CALL_BY_VERB: Mapping[str, type[_Call]] = {
    verb: create_model(
        f"{facts.__name__}Call",
        __base__=_Call,
        result=(facts, ...),
        parameters=(_PARAMETERS_BY_VERB.get(verb, _NoParameters), ...),
    )
    for verb, facts in FACTS_BY_VERB.items()
}


class PairedParameters(_Facts):
    """The canonical `on` of a paired call: each `data`-side column to the other
    side's column holding the same entities."""

    on: dict[str, str] = Field(min_length=1)


# The verbs whose result is `PairedFacts` when their parameters set `on`.
_PAIRED_VERBS = frozenset({"compare", "sum_of"})
_PAIRED_CALL = create_model(
    "PairedFactsCall",
    __base__=_Call,
    result=(PairedFacts, ...),
    parameters=(PairedParameters, ...),
)


class ResolvedPeriod(BaseModel):
    """One relative period of a computed recipe and the literal it was filled
    with, as the answer's `resolved_periods` lists it."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    offset: int = Field(le=0)
    period: str


class RecomputedInput(BaseModel):
    """A derived input the runner computed again under the call's latest year:
    its pair, its top verb (`None` when its recipe names none), and the latest
    year it took alone."""

    model_config = ConfigDict(frozen=True)

    spec_id: str
    content_version: str
    verb: str | None
    latest: str


class Rolling(BaseModel):
    """The latest year a call's relative periods were filled from: `latest`,
    each relative period with its literal (`periods`, by offset), the derived
    inputs computed again under `latest` (`recomputed`), and those whose own
    latest year could not be read (`unconfirmed`)."""

    model_config = ConfigDict(frozen=True)

    latest: str
    periods: tuple[ResolvedPeriod, ...]
    recomputed: tuple[RecomputedInput, ...] = ()
    unconfirmed: tuple[FrameRef, ...] = ()


class VerbSummary(BaseModel):
    """A verb call's summary, from which its digest and its `VerbResult` are built.

    `result` is the verb's `*Facts`. `derived` is the derived marker's detail
    (`frame_ref_resolution.DerivedMarker`), `None` when the result carries none.
    `rolling` is the latest year the call's relative periods were filled from,
    which the answer states beside the summary, `None` for a call with none.
    `stat_vars_summed` is each dataset version the call read summed over its
    StatVars, which the answer also states beside the summary.
    """

    model_config = ConfigDict(extra="ignore", frozen=True, arbitrary_types_allowed=True)

    verb: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    spec_id: str
    content_version: str
    frame_content_version: str
    rows: int = Field(ge=0)
    role_keys: tuple[str, ...] = ()
    stat_var_count: int = Field(ge=0)
    dropped_key_count: int = Field(default=0, ge=0)
    right_dropped_key_count: int = Field(default=0, ge=0)
    ranked_before_limit: int | None = Field(default=None, ge=0)
    exclusions: tuple[SummaryExclusion, ...] = ()
    time: SummaryTime = Field(default_factory=SummaryObservation)
    execution_identity: ExecutionIdentity
    derived: dict[str, Any] | None = None
    result: Any
    rolling: Rolling | None = None
    stat_vars_summed: tuple[StatVarsSummed, ...] = ()

    @classmethod
    def parse(cls, summary: Mapping[str, Any]) -> VerbSummary:
        """`summary` read into typed facts.

        Raises:
            pydantic.ValidationError: `summary` is not a verb summary of a verb
                these tools call, or its `result` or `parameters` do not fit
                its verb's facts or the parameters its digest reads.
            KeyError: `summary` names a verb with no facts model.
        """
        call = _validated_call(summary, full=False)
        return cls.model_validate({**summary, "result": call.result})

    def verb_result(self) -> VerbResult:
        """The `VerbResult` a tool returns as `structuredContent`. An exclusion whose
        reason or side the declared output schema does not hold is left out of it and
        logged; the digest still names it."""
        undeclared = [exclusion for exclusion in self.exclusions if not exclusion.declared()]
        for exclusion in undeclared:
            logger.warning(
                "dfo-apis stated exclusion reason %r, side %r, which VerbResult does not "
                "declare; it is left out of structuredContent",
                exclusion.reason,
                exclusion.side,
            )
        fields = self.model_dump(include=set(VerbResult.model_fields), mode="json")
        fields["exclusions"] = [
            exclusion.model_dump(mode="json")
            for exclusion in self.exclusions
            if exclusion.declared()
        ]
        return VerbResult.model_validate(fields)
