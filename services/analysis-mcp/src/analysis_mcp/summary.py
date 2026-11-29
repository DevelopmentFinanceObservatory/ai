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
digest shows at most `LIST_CAP` of each. The facts models accept one shape, the
bounded one, stamped `LIST_CAP` under `LIST_CAP_STAMP`: every count stated, and
each list cut to the entries a digest shows, `min(count, cap)` of them. Each
model checks that shape and changes nothing (`_check_bounded`). Three kinds of
list are cut another way: a keyed share_of holds every share of up to `LIST_CAP`
keys, each key stated with its share count (`key_share_counts`), so its shares
number more than `min(count, cap)`; each one-sided pair keeps only the periods
the other side reports; and `left_out` and the two-sided key lists hold their
head, the first `min(count, cap)` in list order, where the other lists hold the
largest. A summary's parameters are checked first. A full summary, which has no
stamp, is then cut to the bounded shape on its JSON (`reduce_raw`): each cut
reads only the scalar leaves it ranks or groups on, which the models also read
strictly (`ReadNumber` and the rest), states each count as the length of the
whole list, and leaves the entries it drops unread. A full summary that states a
count already is refused. A stamped summary is validated as sent. Entries
ordered by a framework rule (canonical, chronological) are chosen by magnitude
(`capped`), ties to the earlier entry, and kept in list order; ranks are kept in
rank order, the head of each block.

A `compare` or `sum_of` with `on` gives its result in the paired form
(`dfo_analysis_engine.engine.paired.PairedResult`), which `PairedFacts` reads in
place of the verb's own facts, chosen by the `on` its parameters state. It is
bounded as the other results are: its cells are the `LIST_CAP` largest, and each
list of what it leaves out holds its head, the first `NAMED_CAP` (`_paired_cut`).
"""

from __future__ import annotations

import heapq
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
    Strict,
    ValidationError,
    ValidationInfo,
    create_model,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

from analysis_mcp.result import StatVarsSummed, VerbResult

logger = logging.getLogger(__name__)

type KeyPairs = tuple[tuple[str, str], ...]

# The scalar leaves a reduction's cuts read (`reduce_raw`), each read strictly, as the
# cuts read them: a number is a JSON integer or float, a rank or limit a JSON integer,
# and a period or key part a JSON string, so an entry is read the same way whether a
# cut reads it or only the model does.
type ReadNumber = Annotated[float, Strict()]
type ReadInteger = Annotated[int, Strict()]
type ReadText = Annotated[str, Strict()]
type ReadKey = tuple[tuple[ReadText, ReadText], ...]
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
    return [items[i] for i in _largest([abs(magnitude(item)) for item in items])]


def _largest(sizes: Sequence[float]) -> list[int]:
    """The positions of the `LIST_CAP` largest `sizes`, ties to the earlier, in order.
    `heapq.nlargest` keeps only the `LIST_CAP` it holds, and breaks ties as a stable
    descending sort does."""
    return sorted(heapq.nlargest(LIST_CAP, range(len(sizes)), key=sizes.__getitem__))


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


class _BoundedFacts(_Facts):
    """A verb's result facts, in the bounded shape: each list holding the entries a
    digest shows, `min(count, cap)` of them, beside the count of the whole list
    (`_check_bounded`). A rank result's blocks are checked against the call's
    `partition_by` when the validation context names it."""

    @model_validator(mode="after")
    def _bounded(self, info: ValidationInfo) -> Self:
        _check_bounded(self)
        if isinstance(self, RankFacts):
            blocks = ranks_by_block(self)
            _check_ranks(self, blocks)
            check_rank_blocks(blocks, partition_by=(info.context or {}).get(_PARTITION_BY))
        return self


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
    value: ReadNumber
    row_count: int
    time_period_min: str
    time_period_max: str
    value_period: str | None = None


class AggregateFacts(_BoundedFacts):
    resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    realised_coverage_fraction: float
    skipped_cell_count: int
    expected_cell_count: int
    present_cell_count: int
    group_summaries: tuple[GroupSummary, ...]
    group_summary_count: int = Field(ge=0)
    period_label: str | None = None
    pooled_parties: tuple[PooledParties, ...] = ()


class EntityGrowth(_Facts):
    entity_key: KeyPairs
    value_start: float
    value_end: float
    growth_rate: ReadNumber


class GrowthFacts(_BoundedFacts):
    resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    entity_growths: tuple[EntityGrowth, ...]
    entity_growth_count: int = Field(ge=0)
    change: Literal["relative", "absolute"]


class EntityRank(_Facts):
    entity_key: ReadKey
    value: float
    rank: ReadInteger
    row_count: int
    coverage_fraction: float
    time_period: ReadText


class RankPartition(_Facts):
    """A partition of a rank block: its key and how many entries it ranks."""

    key: KeyPairs
    count: int = Field(ge=1)


class RankBlock(_Facts):
    """One block of a rank digest: one period's ranks when ranked per period
    (`time_period`), else every rank within the limit. `count` is the ranks it
    holds. Partitioned, `partitions` are those it shows, with their sizes, and
    `omitted_partitions` the first `LIST_CAP` of the `omitted_partition_count`
    it does not, and `partition_count`, stated whenever partitions are, is both."""

    time_period: str | None = None
    count: int = Field(ge=0)
    partition_count: int = Field(default=0, ge=0)
    partitions: tuple[RankPartition, ...] = ()
    omitted_partitions: tuple[RankPartition, ...] = ()
    omitted_partition_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _bounded(self) -> Self:
        _check_held(
            "omitted_partitions", self.omitted_partitions, self.omitted_partition_count, LIST_CAP
        )
        if not (self.partitions or self.omitted_partitions):
            return self
        if "partition_count" not in self.model_fields_set:
            raise ValueError("a rank block that states partitions states no partition_count")
        if self.partition_count != len(self.partitions) + self.omitted_partition_count:
            raise ValueError(
                f"partition_count is {self.partition_count}, not the {len(self.partitions)} "
                f"partitions shown and {self.omitted_partition_count} omitted"
            )
        # Every partition holds a rank, so those omitted past the list hold one each at
        # least, and with every omitted partition listed the counts are the block's.
        listed = sum(partition.count for partition in (*self.partitions, *self.omitted_partitions))
        unlisted = self.omitted_partition_count - len(self.omitted_partitions)
        if listed + unlisted > self.count or (not unlisted and listed != self.count):
            raise ValueError(
                f"the partitions' counts ({listed}, and {unlisted} unlisted) do not make the "
                f"block's {self.count}"
            )
        return self


class RankFacts(_BoundedFacts):
    """`entity_ranks` holds the ranks the digest shows, the head of each block in
    rank order, `entity_rank_count` counts every ranked entry and `kept_rank_count`
    those within `limit`, and `rank_blocks` states each block: one per period ranked
    when `per_period`, each naming its `time_period`, else one."""

    resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    aggregation: str | None = None
    window_start: str | None = None
    window_end: str | None = None
    periods_in_window: tuple[str, ...]
    overall_coverage_fraction: float
    entity_ranks: tuple[EntityRank, ...]
    per_period: Annotated[bool, Strict()]
    limit: ReadInteger | None = None
    private_parties: ReadKey = ()
    entity_rank_count: int = Field(ge=0)
    kept_rank_count: int = Field(ge=0)
    rank_blocks: tuple[RankBlock, ...]


class PeriodComparison(_Facts):
    time_period: str
    left_value: float
    right_value: float
    delta: ReadNumber


class CompareFacts(_BoundedFacts):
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
    period_comparison_count: int = Field(ge=0)


class PeriodSum(_Facts):
    time_period: str
    left_value: float
    right_value: float
    value: ReadNumber


class PeriodLeftOut(_Facts):
    time_period: str
    side: Literal["left", "right"]
    value: float


class SumOfFacts(_BoundedFacts):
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
    period_sum_count: int = Field(ge=0)
    left_out: tuple[PeriodLeftOut, ...] = ()
    left_out_count: int = Field(ge=0)


class PairedCell(_Facts):
    """One paired member and period: both sides' values and the result's, `key`
    naming the member as the call's `data` side names it."""

    key: ReadKey
    time_period: str
    left_value: float
    right_value: float
    value: ReadNumber


class PairedFacts(_BoundedFacts):
    """A `compare` or `sum_of` paired member by member with `on`. `value` is right
    minus left for a `compare` and left plus right for a `sum_of`. Each member a side
    holds and the other lacks is under that side's own column names; every other
    key is under the names of the `data_side`.

    `cells` holds the cells a digest shows, the `LIST_CAP` largest by magnitude
    (`capped`), and `cell_count` counts every cell. `member_count` counts every
    paired member, those sharing no period included. Each list of what the result
    leaves out holds its first `NAMED_CAP` entries beside its count; a one-sided
    pair keeps every period it holds, since the digest names no period apart from
    its pair. `left_entities` and `right_entities` are the entity columns each side
    was narrowed to, as `CompareFacts` states them.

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
    left_unmatched_key_count: int = Field(ge=0)
    right_unmatched_keys: tuple[KeyPairs, ...] = ()
    right_unmatched_key_count: int = Field(ge=0)
    keys_without_shared_period: tuple[KeyPairs, ...] = ()
    key_without_shared_period_count: int = Field(ge=0)
    left_only_periods: tuple[KeyPeriods, ...] = ()
    left_only_key_count: int = Field(ge=0)
    right_only_periods: tuple[KeyPeriods, ...] = ()
    right_only_key_count: int = Field(ge=0)


class PeriodShare(_Facts):
    time_period: str
    numerator_value: float
    denominator_value: float
    percent: ReadNumber
    key: ReadKey = ()


class _TwoSidedFacts(_BoundedFacts):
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
    unmatched_key_count: int = Field(ge=0)
    keys_without_shared_period: tuple[KeyPairs, ...] = ()
    key_without_shared_period_count: int = Field(ge=0)
    numerator_only_periods: tuple[KeyPeriods, ...] = ()
    numerator_only_key_count: int = Field(ge=0)
    denominator_only_periods: tuple[KeyPeriods, ...] = ()
    denominator_only_key_count: int = Field(ge=0)
    key_count: int = Field(ge=0)
    numerator_pooled: tuple[PooledParties, ...] = ()
    denominator_pooled: tuple[PooledParties, ...] = ()


class KeyShareCount(_Facts):
    """A key a keyed share_of shows, and how many shares it has in the whole result."""

    key: ReadKey
    count: int = Field(ge=1)


class ShareOfFacts(_TwoSidedFacts):
    """Keyed, `period_shares` holds every share of the keys the digest shows, and
    `key_share_counts` states each of those keys with how many shares it has; un-keyed,
    the shares it shows, `key_share_counts` is empty, and `first_share` and
    `latest_share` are the first and the latest of all."""

    period_shares: tuple[PeriodShare, ...]
    period_share_count: int = Field(ge=0)
    key_share_counts: tuple[KeyShareCount, ...]
    first_share: PeriodShare | None = None
    latest_share: PeriodShare | None = None


class PeriodQuotient(_Facts):
    time_period: str
    numerator_value: float
    denominator_value: float
    quotient: ReadNumber
    key: ReadKey = ()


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
    period_quotient_count: int = Field(ge=0)
    keys_with_zero_denominator: tuple[KeyPairs, ...] = ()
    key_with_zero_denominator_count: int = Field(ge=0)
    zero_denominator_cell_count: int = Field(ge=0)
    zero_denominator_periods: tuple[str, ...] = ()
    zero_denominator_period_count: int = Field(ge=0)


class MatchedKey(_Facts):
    key: KeyPairs
    time_period: str
    left_value: ReadNumber
    right_value: ReadNumber


class JoinFacts(_BoundedFacts):
    """`matched_keys` holds the keys a digest shows, and `matched_key_count` counts
    every matched key."""

    left_resolved_unit: Unit = None
    right_resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    join_keys: tuple[str, ...]
    right_key_columns: tuple[str, ...]
    matched_keys: tuple[MatchedKey, ...]
    matched_key_count: int = Field(ge=0)
    left_dropped_key_count: int
    right_dropped_key_count: int


class FilterRowSummary(_Facts):
    row_key: KeyPairs
    value: ReadNumber
    unit: Unit = None


class FilterFacts(_BoundedFacts):
    """`kept_row_summaries` holds the rows a digest shows, and
    `kept_row_summary_count` counts every kept row's summary."""

    total_row_count: int
    kept_row_count: int
    dropped_row_count: int
    kept_row_summaries: tuple[FilterRowSummary, ...]
    kept_row_summary_count: int = Field(ge=0)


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


# The bounded shape. Each facts model checks that a result holds it, and changes
# nothing: every list cut to the entries a digest shows, `min(count, cap)` of them,
# beside its stated count.

# The validation context key naming the call's `partition_by`.
_PARTITION_BY = "partition_by"

# Each list a facts model caps by its count, with that count and its cap.
type _Capped = tuple[tuple[str, str, int], ...]

_TWO_SIDED_CAPPED: _Capped = (
    ("unmatched_keys", "unmatched_key_count", NAMED_CAP),
    ("keys_without_shared_period", "key_without_shared_period_count", NAMED_CAP),
    ("numerator_only_periods", "numerator_only_key_count", NAMED_CAP),
    ("denominator_only_periods", "denominator_only_key_count", NAMED_CAP),
)
_CAPPED: Mapping[type[_BoundedFacts], _Capped] = {
    AggregateFacts: (("group_summaries", "group_summary_count", LIST_CAP),),
    GrowthFacts: (("entity_growths", "entity_growth_count", LIST_CAP),),
    CompareFacts: (("period_comparisons", "period_comparison_count", LIST_CAP),),
    SumOfFacts: (
        ("period_sums", "period_sum_count", LIST_CAP),
        ("left_out", "left_out_count", LIST_CAP),
    ),
    ShareOfFacts: _TWO_SIDED_CAPPED,
    QuotientOfFacts: (
        *_TWO_SIDED_CAPPED,
        ("period_quotients", "period_quotient_count", LIST_CAP),
        ("keys_with_zero_denominator", "key_with_zero_denominator_count", NAMED_CAP),
        ("zero_denominator_periods", "zero_denominator_period_count", NAMED_CAP),
    ),
    JoinFacts: (("matched_keys", "matched_key_count", LIST_CAP),),
    FilterFacts: (("kept_row_summaries", "kept_row_summary_count", LIST_CAP),),
    RankFacts: (),
    PairedFacts: (
        ("cells", "cell_count", LIST_CAP),
        ("left_unmatched_keys", "left_unmatched_key_count", NAMED_CAP),
        ("right_unmatched_keys", "right_unmatched_key_count", NAMED_CAP),
        ("keys_without_shared_period", "key_without_shared_period_count", NAMED_CAP),
        ("left_only_periods", "left_only_key_count", NAMED_CAP),
        ("right_only_periods", "right_only_key_count", NAMED_CAP),
    ),
}


def _check_held(name: str, held: Sequence[object], count: int, cap: int) -> None:
    if len(held) != min(count, cap):
        raise ValueError(
            f"{name} holds {len(held)} entries, and a list of {count} cut to {cap} holds "
            f"{min(count, cap)}"
        )


def _check_bounded(facts: _BoundedFacts) -> None:
    """Refuse `facts` unless each list holds `min(count, cap)` entries of its stated
    count, and the shares, quotients and ranks hold what their counts imply."""
    for name, count, cap in _CAPPED[type(facts)]:
        _check_held(name, getattr(facts, name), getattr(facts, count), cap)
    if isinstance(facts, ShareOfFacts | QuotientOfFacts):
        _check_one_sided(facts)
    if isinstance(facts, ShareOfFacts):
        _check_shares(facts)
    if isinstance(facts, QuotientOfFacts):
        _check_quotients(facts)
    if isinstance(facts, PairedFacts):
        _check_paired(facts)
    if isinstance(facts, CompareFacts) and facts.period_comparison_count != len(
        facts.intersected_periods
    ):
        raise ValueError("period_comparison_count is not the count of intersected_periods")
    if isinstance(facts, SumOfFacts):
        _check_sum_of(facts)


def _check_sum_of(facts: SumOfFacts) -> None:
    """Refuse a `sum_of` whose counts differ from its periods: one sum per intersected
    period, and one left-out entry per period only one side reports."""
    if facts.period_sum_count != len(facts.intersected_periods):
        raise ValueError("period_sum_count is not the count of intersected_periods")
    one_sided = set(facts.left_periods) ^ set(facts.right_periods)
    if facts.left_out_count != len(one_sided):
        raise ValueError("left_out_count is not the count of periods one side alone reports")


def _check_one_sided(facts: ShareOfFacts | QuotientOfFacts) -> None:
    """Refuse a one-sided pair whose periods are empty or reach past what the other
    side reports, since the digest names them as periods only one side reports."""
    for name, pairs, other in (
        ("numerator_only_periods", facts.numerator_only_periods, facts.denominator_periods),
        ("denominator_only_periods", facts.denominator_only_periods, facts.numerator_periods),
    ):
        reported = set(other)
        for _, periods in pairs:
            if not periods or not reported.issuperset(periods):
                raise ValueError(f"a pair of {name} holds periods the other side does not report")


def _check_shares(facts: ShareOfFacts) -> None:
    """Keyed, the shares hold every share of `min(key_count, LIST_CAP)` keys, each key
    as many as `key_share_counts` states; un-keyed, `min(period_share_count, LIST_CAP)`
    shares, with the first and the latest of all beside them (`_check_first_latest`)."""
    shares = facts.period_shares
    if len(shares) > facts.period_share_count or facts.key_count > facts.period_share_count:
        raise ValueError("period_shares holds more shares or keys than period_share_count")
    held: dict[KeyPairs, int] = {}
    for share in shares:
        held[share.key] = held.get(share.key, 0) + 1
    if any(share.key for share in shares):
        if facts.first_share is not None or facts.latest_share is not None:
            raise ValueError("a keyed share_of states a first_share or latest_share")
        _check_held("the keys of period_shares", tuple(held), facts.key_count, LIST_CAP)
        stated = {entry.key: entry.count for entry in facts.key_share_counts}
        if len(stated) != len(facts.key_share_counts) or stated != held:
            raise ValueError("a key period_shares shows holds other than its key_share_counts")
        return
    if facts.key_share_counts:
        raise ValueError("an un-keyed share_of states key_share_counts")
    if facts.period_share_count != len(facts.matched_periods):
        raise ValueError("period_share_count is not the count of matched_periods")
    _check_held("period_shares", shares, facts.period_share_count, LIST_CAP)
    _check_held("the keys of period_shares", tuple(held), facts.key_count, 1)
    _check_first_latest(facts)


def _check_first_latest(facts: ShareOfFacts) -> None:
    """Refuse an un-keyed share_of's `first_share` and `latest_share` unless both are
    stated when it holds shares and neither when it holds none, the first is no later
    than any shown share and the latest no earlier, and each is the shown share of its
    period when one is shown."""
    first, latest = facts.first_share, facts.latest_share
    if not facts.period_share_count:
        if first is not None or latest is not None:
            raise ValueError("a share_of of no shares states a first_share or latest_share")
        return
    if first is None or latest is None:
        raise ValueError("an un-keyed share_of states no first_share or latest_share")
    if (
        first.time_period != facts.matched_periods[0]
        or latest.time_period != facts.matched_periods[-1]
    ):
        raise ValueError("first_share or latest_share is of a period other than the matched ones")
    periods = [share.time_period for share in facts.period_shares]
    if not first.time_period <= min(periods) <= max(periods) <= latest.time_period:
        raise ValueError("first_share is later, or latest_share earlier, than a shown share")
    for end in (first, latest):
        shown = [share for share in facts.period_shares if share.time_period == end.time_period]
        if shown and shown != [end]:
            raise ValueError(f"the share of {end.time_period} differs from the one shown")


def _check_quotients(facts: QuotientOfFacts) -> None:
    if facts.zero_denominator_cells:
        raise ValueError("a bounded quotient_of holds zero_denominator_cells")
    cells, periods = facts.zero_denominator_cell_count, facts.zero_denominator_period_count
    if periods > cells or (cells and not periods):
        raise ValueError(
            f"{cells} zero-denominator cell(s) do not fall in {periods} zero-denominator period(s)"
        )
    if list(facts.zero_denominator_periods) != sorted(facts.zero_denominator_periods):
        raise ValueError("zero_denominator_periods is not sorted")
    keys = {quotient.key for quotient in facts.period_quotients}
    if not len(keys) <= facts.key_count <= facts.period_quotient_count:
        raise ValueError("key_count does not fit the quotients")


def _check_paired(facts: PairedFacts) -> None:
    """Refuse a paired result unless `member_count` holds the members its shown cells
    name and those sharing no period, and `cell_count` a cell of each member that
    shares one."""
    shown = len({cell.key for cell in facts.cells})
    paired = facts.member_count - facts.key_without_shared_period_count
    if facts.cell_count > facts.member_count * len(facts.intersected_periods):
        raise ValueError(
            f"{facts.cell_count} cell(s) are more than {facts.member_count} member(s) "
            f"over {len(facts.intersected_periods)} intersected period(s)"
        )
    if paired < shown or facts.cell_count < paired:
        raise ValueError(
            f"{facts.member_count} paired member(s), {facts.key_without_shared_period_count} "
            f"sharing no period, do not fit {facts.cell_count} cell(s) of which {shown} "
            "member(s) are shown"
        )


type BlockRanks = Sequence[tuple[RankBlock, Sequence[EntityRank]]]


def ranks_by_block(facts: RankFacts) -> BlockRanks:
    """Each of `facts`' rank blocks beside the shown ranks it holds, in list order:
    every shown rank for a ranking overall, else those of the block's `time_period`.
    The ranks are grouped in one pass, so a check or a renderer that reads each
    block's ranks costs one pass over them however many periods there are."""
    if not facts.per_period:
        return [(block, facts.entity_ranks) for block in facts.rank_blocks]
    by_period: dict[str | None, list[EntityRank]] = {}
    for rank in facts.entity_ranks:
        by_period.setdefault(rank.time_period, []).append(rank)
    return [(block, by_period.get(block.time_period, [])) for block in facts.rank_blocks]


def _check_ranks(facts: RankFacts, blocks: BlockRanks) -> None:
    """Refuse ranks unless `kept_rank_count` is at most `entity_rank_count` and the
    blocks' counts sum to it; no shown rank is past `limit`; there is one block of no
    `time_period` for a ranking overall, or one per distinct `time_period` per period;
    each block holds `min(count, LIST_CAP)` of the shown ranks; and each ranking a
    block shows (the block, or each partition it shows) starts at rank 1 and never
    decreases, in list order."""
    if facts.kept_rank_count > facts.entity_rank_count:
        raise ValueError("kept_rank_count is more than entity_rank_count")
    if facts.limit is None and facts.kept_rank_count != facts.entity_rank_count:
        raise ValueError("a ranking with no limit keeps every rank, and kept_rank_count does not")
    if sum(block.count for block, _ in blocks) != facts.kept_rank_count:
        raise ValueError("the rank blocks do not count kept_rank_count ranks")
    if facts.limit is not None and any(rank.rank > facts.limit for rank in facts.entity_ranks):
        raise ValueError(f"entity_ranks holds a rank past the limit of {facts.limit}")
    if not facts.per_period:
        if len(blocks) != 1 or blocks[0][0].time_period is not None:
            raise ValueError("a ranking overall states one rank block, of no time_period")
    else:
        periods = [block.time_period for block, _ in blocks]
        if None in periods or len(set(periods)) != len(periods):
            raise ValueError("a ranking per period states one rank block per time_period")
    for block, ranks in blocks:
        _check_held(f"entity_ranks of {block.time_period}", ranks, block.count, LIST_CAP)
        _check_heads(block, ranks)
    if sum(min(block.count, LIST_CAP) for block, _ in blocks) != len(facts.entity_ranks):
        raise ValueError("entity_ranks holds ranks of no rank block")


def _check_heads(block: RankBlock, ranks: Sequence[EntityRank]) -> None:
    """Refuse `ranks`, those `block` shows, unless each ranking among them starts at
    rank 1 and never decreases: the block's, or each shown partition's, keyed by the
    columns its partitions name."""
    within = {column for partition in block.partitions for column, _ in partition.key}
    rankings: dict[KeyPairs, list[int]] = {}
    for rank in ranks:
        key = tuple(pair for pair in rank.entity_key if pair[0] in within)
        rankings.setdefault(key, []).append(rank.rank)
    for numbers in rankings.values():
        if numbers[0] != 1 or numbers != sorted(numbers):
            raise ValueError(
                f"a rank block shows ranks {numbers[:3]}..., not the head of a ranking"
            )


def check_rank_blocks(blocks: BlockRanks, *, partition_by: Sequence[str] | None) -> None:
    """Refuse rank blocks, each beside its shown ranks (`ranks_by_block`), that state
    partitions for a call ranked within none, or none for a call ranked within some,
    and partitioned blocks whose shown ranks fall in no partition they show, or show
    other than `preview_counts` gives each partition from its count. `partition_by` is
    `None` when unknown.

    Raises:
        ValueError: The blocks do not fit a call ranked within `partition_by`.
    """
    if partition_by is None:
        return
    within = frozenset(partition_by)
    for block, ranks in blocks:
        stated = bool(block.partitions or block.omitted_partitions)
        if partition_by and block.count and not stated:
            raise ValueError("a rank block of a partitioned call states no partitions")
        if not partition_by and stated:
            raise ValueError("a rank block of a call with no partition_by states partitions")
        if not within:
            continue
        counts = {partition.key: partition.count for partition in block.partitions}
        shown: dict[KeyPairs, int] = {}
        for rank in ranks:
            key = tuple(pair for pair in rank.entity_key if pair[0] in within)
            if key not in counts:
                raise ValueError(f"a shown rank's partition {key} is not among its block's")
            shown[key] = shown.get(key, 0) + 1
        previewed = preview_counts(list(counts.values()), LIST_CAP)
        for (key, count), expected in zip(counts.items(), previewed, strict=True):
            if shown.get(key, 0) != expected:
                raise ValueError(
                    f"the partition {key} of {count} shows {shown.get(key, 0)} ranks, "
                    f"not the {expected} a preview of {LIST_CAP} shows"
                )


# The reduction of a full result, on its JSON. Each cut reads only the fields it
# ranks or groups on, refusing one of another type, and states each list's count
# as its length; the entries it keeps are read into the facts model afterwards.


class _MalformedError(Exception):
    """A full result whose reduction cannot read the value at `loc`."""

    def __init__(self, loc: tuple[str | int, ...], message: str, value: object) -> None:
        self.loc = loc
        self.message = message
        self.value = value
        super().__init__(message)


def _listed(result: Mapping[str, Any], name: str) -> Sequence[Any] | None:
    """`result`'s list `name`, `None` when absent."""
    if name not in result:
        return None
    value = result[name]
    if not isinstance(value, list | tuple):
        raise _MalformedError((name,), "a list of a result is a JSON array", value)
    return value


def _entry(listed: Sequence[Any], name: str, position: int) -> Mapping[str, Any]:
    entry = listed[position]
    if not isinstance(entry, Mapping):
        raise _MalformedError((name, position), "an entry of a result's list is an object", entry)
    return entry


_NUMBER = (int, float)


def _values(
    listed: Sequence[Any], name: str, field_name: str, kinds: tuple[type, ...]
) -> list[Any]:
    """The `field_name` of every entry of `name`, each of exactly a type of `kinds`, so
    a JSON boolean is no number. Read in one pass, and again entry by entry only to
    place a malformed one."""
    try:
        values = [entry[field_name] for entry in listed]
    except (KeyError, TypeError, IndexError):
        values = None
    if values is not None and all(type(value) in kinds for value in values):
        return values
    for position in range(len(listed)):
        value = _entry(listed, name, position).get(field_name)
        if type(value) not in kinds:
            kind = " or ".join(kind.__name__ for kind in kinds)
            raise _MalformedError(
                (name, position, field_name), f"the value is a JSON {kind}", value
            )
    raise _MalformedError((name,), "an entry of a result's list is an object", listed)


def _integer(value: object, loc: tuple[str | int, ...]) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _MalformedError(loc, "the value is an integer", value)
    return value


def _text(value: object, loc: tuple[str | int, ...]) -> str:
    if not isinstance(value, str):
        raise _MalformedError(loc, "the value is a string", value)
    return value


def _pair(value: object, loc: tuple[str | int, ...]) -> tuple[str, str]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise _MalformedError(loc, "a key pair is a [column, value] array", value)
    return _text(value[0], loc), _text(value[1], loc)


def _key(value: object, loc: tuple[str | int, ...]) -> KeyPairs:
    if not isinstance(value, list | tuple):
        raise _MalformedError(loc, "a key is an array of [column, value] pairs", value)
    return tuple(_pair(pair, loc) for pair in value)


def _entry_key(listed: Sequence[Any], name: str, position: int, field_name: str) -> KeyPairs:
    """The key `field_name` of `name`'s entry at `position`, `()` when absent."""
    return _key(_entry(listed, name, position).get(field_name, ()), (name, position, field_name))


def _periods(result: Mapping[str, Any], name: str) -> list[str]:
    return [_text(period, (name, i)) for i, period in enumerate(_listed(result, name) or ())]


@dataclass(frozen=True, kw_only=True)
class _Cut:
    """How a reduction cuts one full result.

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


def _merged(*cuts: _Cut) -> _Cut:
    return _Cut(
        kept={name: kept for cut in cuts for name, kept in cut.kept.items()},
        pairs={name: pairs for cut in cuts for name, pairs in cut.pairs.items()},
        picked={name: picked for cut in cuts for name, picked in cut.picked.items()},
        dropped=tuple(name for cut in cuts for name in cut.dropped),
        stated={name: value for cut in cuts for name, value in cut.stated.items()},
    )


def _head(result: Mapping[str, Any], name: str, count: str, cap: int) -> _Cut:
    listed = _listed(result, name) or ()
    return _Cut(kept={name: range(min(cap, len(listed)))}, stated={count: len(listed)})


def _magnitude_cut(
    result: Mapping[str, Any],
    name: str,
    count: str,
    sizes: Callable[[Sequence[Any]], Sequence[float]],
) -> _Cut:
    """`name` cut to the `LIST_CAP` entries of largest `sizes` (`capped`), which are
    read only of a list longer than the cap."""
    listed = _listed(result, name) or ()
    kept = range(len(listed)) if len(listed) <= LIST_CAP else _largest(sizes(listed))
    return _Cut(kept={name: kept}, stated={count: len(listed)})


def _field_cut(result: Mapping[str, Any], name: str, count: str, field_name: str) -> _Cut:
    """`name` cut by the magnitude of each entry's `field_name`."""
    return _magnitude_cut(
        result,
        name,
        count,
        lambda listed: [abs(value) for value in _values(listed, name, field_name, _NUMBER)],
    )


def _aggregate_cut(result: Mapping[str, Any]) -> _Cut:
    return _field_cut(result, "group_summaries", "group_summary_count", "value")


def _growth_cut(result: Mapping[str, Any]) -> _Cut:
    return _field_cut(result, "entity_growths", "entity_growth_count", "growth_rate")


def _compare_cut(result: Mapping[str, Any]) -> _Cut:
    return _field_cut(result, "period_comparisons", "period_comparison_count", "delta")


def _sum_of_cut(result: Mapping[str, Any]) -> _Cut:
    return _merged(
        _field_cut(result, "period_sums", "period_sum_count", "value"),
        _head(result, "left_out", "left_out_count", LIST_CAP),
    )


def _join_cut(result: Mapping[str, Any]) -> _Cut:
    name = "matched_keys"

    def larger_side(listed: Sequence[Any]) -> list[float]:
        lefts = _values(listed, name, "left_value", _NUMBER)
        rights = _values(listed, name, "right_value", _NUMBER)
        return [max(abs(left), abs(right)) for left, right in zip(lefts, rights, strict=True)]

    return _magnitude_cut(result, name, "matched_key_count", larger_side)


def _filter_cut(result: Mapping[str, Any]) -> _Cut:
    return _field_cut(result, "kept_row_summaries", "kept_row_summary_count", "value")


def _one_sided_cut(result: Mapping[str, Any], name: str, count: str, reported: str) -> _Cut:
    """The pairs of `name`, each (key, periods) one side alone reports under a key,
    cut to the periods the other side `reported` under some key, those left with none
    dropped, then to the first `NAMED_CAP`."""
    other = set(_periods(result, reported))
    kept: list[tuple[int, list[str]]] = []
    for position, pair in enumerate(_listed(result, name) or ()):
        if not isinstance(pair, list | tuple) or len(pair) != 2:
            raise _MalformedError(
                (name, position), "a one-sided pair is a [key, periods] array", pair
            )
        periods = pair[1] if isinstance(pair[1], list | tuple) else None
        if periods is None:
            raise _MalformedError(
                (name, position, 1), "a one-sided pair's periods are an array", pair
            )
        shown = [p for i, p in enumerate(periods) if _text(p, (name, position, 1, i)) in other]
        if shown:
            kept.append((position, shown))
    return _Cut(pairs={name: kept[:NAMED_CAP]}, stated={count: len(kept)})


def _two_sided_cut(result: Mapping[str, Any], keys: Sequence[KeyPairs]) -> _Cut:
    """The lists of what `share_of` and `quotient_of` leave out, and the key count of
    `keys`, those of the result's shares or quotients."""
    return _merged(
        _head(result, "unmatched_keys", "unmatched_key_count", NAMED_CAP),
        _head(result, "keys_without_shared_period", "key_without_shared_period_count", NAMED_CAP),
        _one_sided_cut(
            result, "numerator_only_periods", "numerator_only_key_count", "denominator_periods"
        ),
        _one_sided_cut(
            result, "denominator_only_periods", "denominator_only_key_count", "numerator_periods"
        ),
        _Cut(stated={"key_count": len(set(keys))}),
    )


def _share_of_cut(result: Mapping[str, Any]) -> _Cut:
    """Keyed, the shares of the `LIST_CAP` keys whose largest share is largest, every
    period of each; un-keyed, the `LIST_CAP` largest shares, with the first and the
    latest share beside them."""
    name = "period_shares"
    shares = _listed(result, name) or ()
    keys = [_entry_key(shares, name, position, "key") for position in range(len(shares))]
    two_sided = _two_sided_cut(result, keys)
    counted = _Cut(stated={"period_share_count": len(shares)})
    if any(keys):
        largest: dict[KeyPairs, float] = {}
        for key, percent in zip(keys, _values(shares, name, "percent", _NUMBER), strict=True):
            largest[key] = max(largest.get(key, 0.0), abs(percent))
        shown = set(capped(list(largest), magnitude=largest.__getitem__))
        kept = [position for position, key in enumerate(keys) if key in shown]
        counts: dict[KeyPairs, int] = {}
        for key in keys:
            if key in shown:
                counts[key] = counts.get(key, 0) + 1
        key_share_counts = [{"key": _key_json(key), "count": n} for key, n in counts.items()]
        stated = _Cut(kept={name: kept}, stated={"key_share_counts": key_share_counts})
        return _merged(two_sided, counted, stated)
    picked = {"first_share": (name, 0), "latest_share": (name, len(shares) - 1)} if shares else {}
    return _merged(
        two_sided,
        counted,
        _Cut(stated={"key_share_counts": []}),
        _field_cut(result, name, "period_share_count", "percent"),
        _Cut(picked=picked),
    )


def _quotient_of_cut(result: Mapping[str, Any]) -> _Cut:
    """The `LIST_CAP` largest quotients over every (key, period), and the zero-denominator
    cells as their count and the first `NAMED_CAP` of their sorted periods."""
    name = "period_quotients"
    quotients = _listed(result, name) or ()
    keys = [_entry_key(quotients, name, position, "key") for position in range(len(quotients))]
    cells = _listed(result, "zero_denominator_cells") or ()
    periods = sorted(
        {
            _text(
                _entry(cells, "zero_denominator_cells", position).get("time_period"),
                ("zero_denominator_cells", position, "time_period"),
            )
            for position in range(len(cells))
        }
    )
    return _merged(
        _two_sided_cut(result, keys),
        _field_cut(result, name, "period_quotient_count", "quotient"),
        _head(result, "keys_with_zero_denominator", "key_with_zero_denominator_count", NAMED_CAP),
        _Cut(
            dropped=("zero_denominator_cells",),
            stated={
                "zero_denominator_cell_count": len(cells),
                "zero_denominator_periods": periods[:NAMED_CAP],
                "zero_denominator_period_count": len(periods),
            },
        ),
    )


def _paired_cut(result: Mapping[str, Any]) -> _Cut:
    """The `LIST_CAP` largest cells by magnitude, the first `NAMED_CAP` of each list of
    what the pairing leaves out, and `member_count`: the members the cells name and
    those sharing no period. Every cell's key is read, to count the members."""
    name = "cells"
    cells = _listed(result, name) or ()
    for position in range(len(cells)):
        if "key" not in _entry(cells, name, position):
            raise _MalformedError((name, position, "key"), "a paired cell states its key", None)
    keys = {_entry_key(cells, name, position, "key") for position in range(len(cells))}
    unshared = _listed(result, "keys_without_shared_period") or ()
    return _merged(
        _field_cut(result, name, "cell_count", "value"),
        _head(result, "left_unmatched_keys", "left_unmatched_key_count", NAMED_CAP),
        _head(result, "right_unmatched_keys", "right_unmatched_key_count", NAMED_CAP),
        _head(result, "keys_without_shared_period", "key_without_shared_period_count", NAMED_CAP),
        _head(result, "left_only_periods", "left_only_key_count", NAMED_CAP),
        _head(result, "right_only_periods", "right_only_key_count", NAMED_CAP),
        _Cut(stated={"member_count": len(keys) + len(unshared)}),
    )


def _key_json(key: KeyPairs) -> list[list[str]]:
    return [list(pair) for pair in key]


def _rank_block(
    keys: Mapping[int, KeyPairs],
    positions: Sequence[int],
    *,
    period: str | None,
    within: frozenset[str],
) -> tuple[dict[str, Any], list[int], set[tuple[str, str]]]:
    """One rank block's facts as JSON, the positions of the entries it shows, and the
    key pairs its omitted partitions name. Unpartitioned, a block shows its first
    `LIST_CAP` entries; partitioned, the entries `preview_counts` shares across
    partitions, and names the first `LIST_CAP` partitions it omits."""
    block: dict[str, Any] = {"time_period": period, "count": len(positions)}
    if not within:
        return block, list(positions[:LIST_CAP]), set()
    groups: dict[KeyPairs, list[int]] = {}
    for position in positions:
        key = tuple(pair for pair in keys[position] if pair[0] in within)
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


def _rank_cut(result: Mapping[str, Any], *, partition_by: Sequence[str]) -> _Cut:
    """The ranks within `limit`, one block per period when ranked per period and one
    block otherwise (`_rank_block`), the entries the blocks show kept in list order,
    and the private parties among the pairs they name."""
    name = "entity_ranks"
    ranks = _listed(result, name) or ()
    per_period = result.get("per_period")
    if not isinstance(per_period, bool):
        raise _MalformedError(("per_period",), "per_period is a boolean", per_period)
    limit = result.get("limit")
    if limit is not None:
        limit = _integer(limit, ("limit",))
    if limit is None:
        kept = list(range(len(ranks)))
    else:
        numbers = _values(ranks, name, "rank", (int,))
        kept = [position for position, rank in enumerate(numbers) if rank <= limit]
    # Ranked overall, one block holds every rank within the limit, if none.
    by_period: dict[str | None, list[int]] = {} if per_period else {None: []}
    for position in kept:
        period = (
            _text(_entry(ranks, name, position).get("time_period"), (name, position, "time_period"))
            if per_period
            else None
        )
        by_period.setdefault(period, []).append(position)
    within = frozenset(partition_by)
    keys: dict[int, KeyPairs] = (
        {position: _entry_key(ranks, name, position, "entity_key") for position in kept}
        if within
        else {}
    )
    blocks: list[dict[str, Any]] = []
    shown: set[int] = set()
    named: set[tuple[str, str]] = set()
    for period, positions in by_period.items():
        block, block_shown, omitted = _rank_block(keys, positions, period=period, within=within)
        blocks.append(block)
        shown.update(block_shown)
        named |= omitted
    named |= {
        pair for position in shown for pair in _entry_key(ranks, name, position, "entity_key")
    }
    private = _listed(result, "private_parties") or ()
    return _Cut(
        kept={
            name: sorted(shown),
            "private_parties": [
                position
                for position, party in enumerate(private)
                if _pair(party, ("private_parties", position)) in named
            ],
        },
        stated={
            "entity_rank_count": len(ranks),
            "kept_rank_count": len(kept),
            "rank_blocks": blocks,
        },
    )


# The kind of a `compare` or `sum_of` call whose parameters set `on`: its result is
# `PairedFacts`, cut and checked under this kind in place of its verb.
PAIRED = "paired"
_PAIRED_VERBS = frozenset({"compare", "sum_of"})


def _kind(summary: Mapping[str, Any]) -> str:
    """The facts `summary`'s result is read as: `PAIRED` for a `compare` or `sum_of`
    whose parameters set `on`, else its verb."""
    verb = str(summary.get("verb"))
    parameters = summary.get("parameters")
    if verb in _PAIRED_VERBS and isinstance(parameters, Mapping) and parameters.get("on"):
        return PAIRED
    return verb


_CUTS: Mapping[str, Callable[[Mapping[str, Any]], _Cut]] = {
    "aggregate": _aggregate_cut,
    "growth": _growth_cut,
    "compare": _compare_cut,
    "sum_of": _sum_of_cut,
    "share_of": _share_of_cut,
    "quotient_of": _quotient_of_cut,
    "join": _join_cut,
    "filter": _filter_cut,
    PAIRED: _paired_cut,
}

# The fields only a bounded result states, by verb: a full result stating one is
# malformed.
_TWO_SIDED_STATED = (
    "unmatched_key_count",
    "key_without_shared_period_count",
    "numerator_only_key_count",
    "denominator_only_key_count",
    "key_count",
)
_BOUNDED_ONLY: Mapping[str, tuple[str, ...]] = {
    "aggregate": ("group_summary_count",),
    "growth": ("entity_growth_count",),
    "compare": ("period_comparison_count",),
    "sum_of": ("period_sum_count", "left_out_count"),
    "share_of": (
        *_TWO_SIDED_STATED,
        "period_share_count",
        "key_share_counts",
        "first_share",
        "latest_share",
    ),
    "quotient_of": (
        *_TWO_SIDED_STATED,
        "period_quotient_count",
        "key_with_zero_denominator_count",
        "zero_denominator_cell_count",
        "zero_denominator_periods",
        "zero_denominator_period_count",
    ),
    "join": ("matched_key_count",),
    "filter": ("kept_row_summary_count",),
    "rank": ("entity_rank_count", "kept_rank_count", "rank_blocks"),
    PAIRED: (
        "cell_count",
        "member_count",
        "left_unmatched_key_count",
        "right_unmatched_key_count",
        "key_without_shared_period_count",
        "left_only_key_count",
        "right_only_key_count",
    ),
}


def _applied(result: Mapping[str, Any], cut: _Cut) -> dict[str, Any]:
    """`result` cut by `cut`, each entry kept as stated. A list `result` does not hold
    stays absent."""
    reduced = {name: value for name, value in result.items() if name not in cut.dropped}
    for name, kept in cut.kept.items():
        if name in result:
            reduced[name] = [result[name][position] for position in kept]
    for name, pairs in cut.pairs.items():
        if name in result:
            listed = result[name]
            reduced[name] = [[listed[position][0], list(shown)] for position, shown in pairs]
    for name, (listed, position) in cut.picked.items():
        reduced[name] = result[listed][position]
    return reduced | dict(cut.stated)


def _refusal(loc: tuple[str | int, ...], message: str, value: object) -> ValidationError:
    return ValidationError.from_exception_data(
        "VerbSummary",
        [
            InitErrorDetails(
                type=PydanticCustomError("malformed_summary", "{message}", {"message": message}),
                loc=loc,
                input=value,
            )
        ],
    )


def reduce_raw(summary: Mapping[str, Any]) -> Mapping[str, Any]:
    """`summary`, a verb call's summary as JSON, in the bounded shape the facts models
    hold: a stamped summary as sent, and a full one with each list of its result a
    digest caps cut to the entries it shows, its count the length of the whole list,
    stamped with `LIST_CAP` under `LIST_CAP_STAMP`. A cut reads only the fields it
    ranks or groups on, so an entry it leaves out is never read.

    Raises:
        pydantic.ValidationError: The summary's parameters do not fit its verb's, the
            full result states a field only a bounded one states, or a field a cut
            reads is malformed.
    """
    kind = _kind(summary)
    if summary.get(LIST_CAP_STAMP) is not None or kind not in _BOUNDED_ONLY:
        return summary
    return _reduced(summary, kind=kind, partition_by=_ranked_within(_parameters(summary, kind)))


def _reduced(
    summary: Mapping[str, Any], *, kind: str, partition_by: tuple[str, ...]
) -> Mapping[str, Any]:
    """`reduce_raw`'s summary, for a call of `kind` (`_kind`) ranked within
    `partition_by`."""
    result = summary.get("result")
    if summary.get(LIST_CAP_STAMP) is not None or not isinstance(result, Mapping):
        return summary
    if stated := [name for name in _BOUNDED_ONLY[kind] if name in result]:
        raise _refusal(
            ("result", stated[0]),
            f"a summary with no {LIST_CAP_STAMP} states the full result, which has no {stated[0]}",
            result[stated[0]],
        )
    try:
        cut = (
            _rank_cut(result, partition_by=partition_by) if kind == "rank" else _CUTS[kind](result)
        )
    except _MalformedError as exc:
        raise _refusal(("result", *exc.loc), exc.message, exc.value) from None
    return {**summary, "result": _applied(result, cut), LIST_CAP_STAMP: LIST_CAP}


def _validated_call(summary: Mapping[str, Any]) -> _Call:
    """`summary`'s result and parameters checked against its verb's facts and
    parameters, the result in the bounded shape (`reduce_raw`).

    Raises:
        pydantic.ValidationError: They do not fit, or the summary is stamped with
            another `LIST_CAP`.
        KeyError: `summary` names a verb with no facts model.
    """
    verb = str(summary.get("verb"))
    if verb not in FACTS_BY_VERB:
        raise KeyError(verb)
    kind = _kind(summary)
    parameters = _parameters(summary, kind)
    partition_by = _ranked_within(parameters)
    bounded = _reduced(summary, kind=kind, partition_by=partition_by)
    if (stamp := bounded.get(LIST_CAP_STAMP)) is not None and stamp != LIST_CAP:
        raise _refusal(
            (LIST_CAP_STAMP,), f"the summary's {LIST_CAP_STAMP} is not {LIST_CAP}", stamp
        )
    return _CALL_BY_KIND[kind].model_validate(
        {"result": bounded.get("result"), "parameters": parameters},
        context={_PARTITION_BY: partition_by},
    )


def _parameters(summary: Mapping[str, Any], kind: str) -> _Facts:
    """`summary`'s parameters checked against those its `kind`'s digest reads
    (`_kind`), checked before any cut reads them, an error placed under `parameters`.

    Raises:
        pydantic.ValidationError: They do not fit.
    """
    checked = _PARAMETERS_CALL_BY_KIND[kind].model_validate(
        {"parameters": summary.get("parameters", {})}
    )
    return checked.parameters


def _ranked_within(parameters: _Facts) -> tuple[str, ...]:
    return parameters.partition_by if isinstance(parameters, RankParameters) else ()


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


class PairedParameters(_Facts):
    """The canonical `on` of a paired call: each `data`-side column to the other
    side's column holding the same entities."""

    on: dict[str, str] = Field(min_length=1)


class _NoParameters(_Facts):
    pass


# The canonical op-spec parameters each kind's digest reads (`_kind`).
_PARAMETERS_BY_KIND: Mapping[str, type[_Facts]] = {
    "aggregate": AggregateParameters,
    "growth": GrowthParameters,
    "rank": RankParameters,
    "filter": FilterParameters,
    PAIRED: PairedParameters,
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


class _ParametersCall(_Facts):
    """A summary's parameters, checked against its verb's, so a field error is placed
    under `parameters`."""

    parameters: Any


# The facts model of each kind (`_kind`): a verb's, and `PairedFacts`.
_FACTS_BY_KIND: Mapping[str, type[ResultFacts]] = {**FACTS_BY_VERB, PAIRED: PairedFacts}

_PARAMETERS_CALL_BY_KIND: Mapping[str, type[_ParametersCall]] = {
    kind: create_model(
        f"{facts.__name__}ParametersCall",
        __base__=_ParametersCall,
        parameters=(_PARAMETERS_BY_KIND.get(kind, _NoParameters), ...),
    )
    for kind, facts in _FACTS_BY_KIND.items()
}

_CALL_BY_KIND: Mapping[str, type[_Call]] = {
    kind: create_model(
        f"{facts.__name__}Call",
        __base__=_Call,
        result=(facts, ...),
        parameters=(_PARAMETERS_BY_KIND.get(kind, _NoParameters), ...),
    )
    for kind, facts in _FACTS_BY_KIND.items()
}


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

    @model_validator(mode="after")
    def _counts_fit_the_result(self) -> Self:
        """A rank result's counts agree with `rows` (the ranks kept) and, where stated,
        `ranked_before_limit` (the ranks before the limit)."""
        if isinstance(self.result, RankFacts):
            if self.rows != self.result.kept_rank_count:
                raise ValueError("rows is not the result's kept_rank_count")
            before = self.ranked_before_limit
            if before is not None and before != self.result.entity_rank_count:
                raise ValueError("ranked_before_limit is not the result's entity_rank_count")
        return self

    @classmethod
    def parse(cls, summary: Mapping[str, Any]) -> VerbSummary:
        """`summary` read into typed facts.

        Raises:
            pydantic.ValidationError: `summary` is not a verb summary of a verb
                these tools call, or its `result` or `parameters` do not fit
                its verb's facts or the parameters its digest reads.
            KeyError: `summary` names a verb with no facts model.
        """
        call = _validated_call(summary)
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
