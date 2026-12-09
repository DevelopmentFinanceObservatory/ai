"""The facts of one verb call, as dfo-apis' analysis runner states them.

`POST /api/datasets/analysis` answers a computed tree with the `summary` of
its top step (`dfo_analysis_engine.calls.VerbCall.summary` in dfo-apis): the
verb, its canonical op-spec `parameters`, every `result.VerbResult` field,
the execution identity, the derived marker, and the engine's result. A unit is
its pin form (`dfo_frame_grammar.grammar.unit_cell_to_json`), and join's
matched keys are their rows.

The result is stated bounded, by the rule spec-kit's client contract states
(`dfo_client_contract.analysis_summary`): under `bounded`, each field the rule's
`SUMMARY_TABLE` declares for the call's kind, each list cut by its rule beside the
count of the whole list, with the three caps stamped beside it (`list_cap`,
`named_cap`, `period_cap`). A summary is read by its envelope (`envelope_kind`): a
served one, normal, omitted or minimal, passes spec-kit's `check_wire_summary` before
any model reads it, which checks its stamps, the byte ceiling, and each cut list and
rank block against the rule; a full one, which states its result whole under `result`,
is bounded and fitted by the same rule (`bound_result`, `fit_summary`), so a full and a
served summary give one set of facts.

`VerbSummary.parse` reads a bounded summary into the typed facts `digest` renders
from. Each `*Facts` model names the result fields its digest reads, under the
engine dataclass's own field names, and ignores the rest. Every list the rule
cuts is read into one `Bounded`, its shown entries beside its count and its
stamped cap, which offers no membership test or iteration, so no reader takes a
set difference over a list that may be cut: the facts a cut list would hide, such
as the periods only one side reports, are stated by the rule itself. Each model
checks the cross-field facts a digest line reads (`_check_bounded`), and changes
nothing. A summary's parameters are checked first.

A summary past the rule's byte ceiling states its header alone, with
`detail_omitted` (the omitted envelope), or its minimal header, which states
`exclusion_counts` in place of `exclusions`; `VerbSummary.result` is then `None`, and
the digest states the header and points to the frame.

`move_facts` keeps the move facts the `Next:` line reads (`common.apis.move_facts`): the
calls the engine checked over the result and the facts that name the other verbs.
dfo-apis states them optionally. They only feed that line, so facts in a shape outside
the contract read as absent (`LineOnly`).

A `compare` or `sum_of` with `on` gives its result in the paired form
(`dfo_analysis_engine.engine.paired.PairedResult`), which `PairedFacts` reads in
place of the verb's own facts, chosen by the `on` its parameters state.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal, Self, get_args

from dfo_analysis_engine.artifact import (
    Exclusion,
    ExclusionReason,
    ExclusionSide,
    Interval,
    Observation,
)
from dfo_client_contract.analysis_summary import (
    CAP_STAMPS,
    LIST_CAP,
    NAMED_CAP,
    OVER_BUDGET_CODE,
    PAIRED,
    PERIOD_CAP,
    FieldBound,
)
from dfo_frame_grammar.grammar import ComposedUnit, UnitCell, unit_cell_from_json
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainValidator,
    Strict,
    StrictBool,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

type KeyPairs = tuple[tuple[str, str], ...]

# The scalar leaves the rule's cuts read (`bound_result`), each read strictly, as the
# cuts read them: a number is a JSON integer or float, a rank or limit a JSON integer,
# and a period or key part a JSON string, so an entry is read the same way whether a
# cut reads it or only the model does.
type ReadNumber = Annotated[float, Strict()]
type ReadInteger = Annotated[int, Strict()]
type ReadText = Annotated[str, Strict()]
type ReadKey = tuple[tuple[ReadText, ReadText], ...]


def _unit(value: object) -> UnitCell | None:
    return unit_cell_from_json(value)


def _composed_unit(value: object) -> ComposedUnit:
    unit = unit_cell_from_json(value)
    if not isinstance(unit, ComposedUnit):
        raise ValueError(f"a composed unit is a {{numerator, denominator}} object, not {value!r}")
    return unit


# A unit cell read from its pin form.
Unit = Annotated[UnitCell | None, PlainValidator(_unit)]


@dataclass(frozen=True, kw_only=True)
class Bounded[T]:
    """A list a bounded summary states: the entries it shows (`shown`), the length of
    the whole list (`count`), and the most entries the rule shows of it (`cap`, from
    the summary's stamps). The list is cut exactly when it shows fewer than `count`.

    It offers no membership test and no iteration: a cut list holds only some of the
    entries, so a reader reads `shown` for what it names and `count` for how many
    there are."""

    shown: tuple[T, ...]
    count: int
    cap: int

    def __post_init__(self) -> None:
        if self.count < 0 or self.cap < 0:
            raise ValueError("a bounded list's count and cap are not negative")
        if len(self.shown) > min(self.count, self.cap):
            raise ValueError(
                f"a list of {self.count} cut to {self.cap} shows {len(self.shown)} entries"
            )

    @property
    def complete(self) -> bool:
        """Whether `shown` holds the whole list."""
        return len(self.shown) == self.count


def _none[T]() -> Bounded[T]:
    """The list a result does not state: no entries."""
    return Bounded(shown=(), count=0, cap=0)


# The stamp naming each cap of the rule's table, and the cap of a list of per-period
# lists (`entity_ranks`, a keyed `period_shares`), the product of two.
_STAMP_BY_CAP: Mapping[int, str] = {cap: stamp for stamp, cap in CAP_STAMPS.items()}
_PRODUCT_CAP = LIST_CAP * PERIOD_CAP
assert len(_STAMP_BY_CAP) == len(CAP_STAMPS) and _PRODUCT_CAP not in _STAMP_BY_CAP


class Caps(BaseModel):
    """The caps a bounded summary is stamped with, each under its name in
    `CAP_STAMPS`: the most entries of a per-row list (`list_cap`), of a list of what a
    result leaves out (`named_cap`), and of a list with one entry per period
    (`period_cap`), the first and the latest `period_cap - 1`."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    list_cap: Annotated[int, Strict()] = Field(default=LIST_CAP, ge=1)
    named_cap: Annotated[int, Strict()] = Field(default=NAMED_CAP, ge=1)
    period_cap: Annotated[int, Strict()] = Field(default=PERIOD_CAP, ge=2)


def _stamped_cap(bound: FieldBound, caps: Caps) -> int:
    """`bound`'s cap as the summary's stamps `caps` state it."""
    if bound.cap is not None and bound.cap in _STAMP_BY_CAP:
        return getattr(caps, _STAMP_BY_CAP[bound.cap])
    if bound.cap == _PRODUCT_CAP:
        return caps.list_cap * caps.period_cap
    raise AssertionError(f"the rule's {bound.name} names no stamped cap")


def folded(stated: Mapping[str, Any], table: Sequence[FieldBound], caps: Caps) -> dict[str, Any]:
    """`stated`, a bounded result, with each list `table` counts folded with its count
    and its stamped cap into one `Bounded` input. A list stated without its count is
    left without one, and refused when read."""
    merged = dict(stated)
    for bound in table:
        if bound.rule == "object":
            if isinstance(inner := merged.get(bound.name), Mapping):
                merged[bound.name] = folded(inner, bound.fields, caps)
            continue
        if bound.count is None or bound.name not in merged:
            continue
        merged[bound.name] = {
            "shown": merged[bound.name],
            "count": merged.pop(bound.count, None),
            "cap": _stamped_cap(bound, caps),
        }
    return merged


_DECLARED_REASONS = frozenset(get_args(ExclusionReason))
_DECLARED_SIDES = frozenset({None, *get_args(ExclusionSide)})

# The validation context keys naming the call's `partition_by` and the summary's caps.
PARTITION_BY = "partition_by"
CAPS = "caps"


def _caps_of(info: ValidationInfo) -> Caps:
    return (info.context or {}).get(CAPS) or Caps()


class Facts(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _BoundedFacts(Facts):
    """A verb's result facts, in the bounded shape: each list holding the entries the
    rule shows of it beside its count (`_check_bounded`), cut to the summary's stamped
    `caps`. A rank result's blocks are checked against the call's `partition_by` when
    the validation context names it."""

    caps: Caps = Field(default_factory=Caps)

    @model_validator(mode="after")
    def _bounded(self, info: ValidationInfo) -> Self:
        _check_bounded(self)
        if isinstance(self, RankFacts):
            blocks = ranks_by_block(self)
            _check_ranks(self, blocks)
            check_rank_blocks(blocks, partition_by=(info.context or {}).get(PARTITION_BY))
        return self


class SummaryExclusion(Exclusion):
    """An `Exclusion` as a summary states it, ignoring fields dfo-apis adds. Its
    `reason` and `side` are open: dfo-apis owns that vocabulary, so a reason or side
    `Exclusion` does not list parses as its text, and a digest names it as written.
    The digests read it as an `Exclusion`, so it widens the two fields in place, which
    a type checker refuses as an override."""

    model_config = ConfigDict(extra="ignore")

    reason: str  # ty: ignore[incompatible-attribute-override]
    side: str | None = None  # ty: ignore[incompatible-attribute-override]

    def declared(self) -> bool:
        """Whether `Exclusion`, the tools' declared output, holds this reason and side."""
        return self.reason in _DECLARED_REASONS and self.side in _DECLARED_SIDES


class ExclusionCount(Facts):
    """The rows a summary's minimal header states left out for one reason on one side,
    in place of its exclusions."""

    reason: str
    side: str | None = None
    rows: int = Field(ge=0)


class DetailOmitted(Facts):
    """What a summary states in place of its result past the rule's byte ceiling."""

    code: str

    @field_validator("code")
    @classmethod
    def _over_budget(cls, code: str) -> str:
        if code != OVER_BUDGET_CODE:
            raise ValueError(f"detail_omitted states the code {OVER_BUDGET_CODE!r}")
        return code


class SummaryObservation(Observation):
    """An `Observation` as a summary states it, ignoring fields dfo-apis adds."""

    model_config = ConfigDict(extra="ignore")


class SummaryInterval(Interval):
    """An `Interval` as a summary states it, ignoring fields dfo-apis adds."""

    model_config = ConfigDict(extra="ignore")


SummaryTime = Annotated[SummaryObservation | SummaryInterval, Field(discriminator="kind")]


class FacetPick(Facts):
    """One facet axis a side resolved to one declared value (`ref`), such as the
    `provenance` it was read from."""

    axis: str
    ref: str


class PooledParties(Facts):
    role: str
    count: int
    total_count: int
    periods: int
    private_count: int | None = None
    private_total_count: int | None = None
    private_value: float | None = None


class SeriesPoints[T](Facts):
    """One series of a per-period list, as the rule states it whatever the cut keeps
    (`series_points` in `dfo_client_contract.analysis_summary`): its key (`()` for the
    one series of an un-keyed list, or an aggregate's `group_key` less its period), how
    many entries it holds, and its entries of the earliest and the latest period and of
    the least and the greatest measure, an extreme that ties going to the earliest
    period. The rule states them for 1 to `list_cap` keys and checks them against the
    list (`check_wire_summary`), so a result past the cap or from a dfo-apis that
    predates them states none."""

    key: ReadKey
    count: int = Field(ge=1)
    first: T
    latest: T
    lowest: T
    highest: T


def unkeyed_points[T](points: Sequence[SeriesPoints[T]]) -> SeriesPoints[T] | None:
    """The points of an un-keyed list's one series, or `None` when the result states
    none or keys its series."""
    match points:
        case (point,) if not point.key:
            return point
        case _:
            return None


class GroupSummary(Facts):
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
    group_summaries: Bounded[GroupSummary]
    series_points: tuple[SeriesPoints[GroupSummary], ...] = ()
    period_label: str | None = None
    pooled_parties: Bounded[PooledParties] = Field(default_factory=_none)


class EntityGrowth(Facts):
    entity_key: KeyPairs
    value_start: float
    value_end: float
    growth_rate: ReadNumber


class GrowthFacts(_BoundedFacts):
    """A growth result's facts. `measure_is_count` says whether the input measure is a
    count (a population, a number of projects): `True`, `False`, or `None` when dfo-apis
    cannot tell or predates the fact."""

    resolved_unit: Unit = None
    measure_is_count: StrictBool | None = None
    warnings: tuple[str, ...] = ()
    entity_growths: Bounded[EntityGrowth]
    change: Literal["relative", "absolute"]


class EntityRank(Facts):
    entity_key: ReadKey
    value: float
    rank: ReadInteger
    row_count: int
    coverage_fraction: float
    time_period: ReadText


class RankTotals(Facts):
    """The totals a rank block or partition states over every rank it holds, those past
    `limit` included (`dfo_client_contract.analysis_summary`'s rank totals): `ranked_total`
    and `kept_total` the sums of every rank and of the ranks within `limit`, null when
    the ranked values do not add up to a total; `ranked_count` how many ranks the total
    sums; `negative_count` how many of them are negative. A summary from a contract
    before them states none, and each reads `None`."""

    ranked_total: float | None = None
    kept_total: float | None = None
    ranked_count: int | None = Field(default=None, ge=0)
    negative_count: int | None = Field(default=None, ge=0)

    @property
    def shares_read(self) -> bool:
        """Whether a share of `ranked_total` reads as a share of the whole: no rank is
        negative and the total is above zero."""
        return self.ranked_total is not None and self.ranked_total > 0 and self.negative_count == 0


class RankPartition(RankTotals):
    """A partition of a rank block: its key and how many entries it ranks."""

    key: KeyPairs
    count: int = Field(ge=1)


class RankBlock(RankTotals):
    """One block of a rank digest: one period's ranks when ranked per period
    (`time_period`), else every rank within the limit. `count` is the ranks it
    holds. Partitioned, `partitions` are those it shows, with their sizes, and
    `omitted_partitions` those it does not, the first `list_cap` named, and
    `partition_count`, stated whenever partitions are, is both."""

    time_period: str | None = None
    count: int = Field(ge=0)
    partition_count: int = Field(default=0, ge=0)
    partitions: tuple[RankPartition, ...] = ()
    omitted_partitions: Bounded[RankPartition] = Field(default_factory=_none)

    @model_validator(mode="before")
    @classmethod
    def _fold_omitted(cls, data: Any, info: ValidationInfo) -> Any:
        """The omitted partitions and their count, as the block states them, folded into
        one `Bounded` of the stamped `list_cap`."""
        if not isinstance(data, Mapping) or "omitted_partitions" not in data:
            return data
        folded = dict(data)
        folded["omitted_partitions"] = {
            "shown": folded["omitted_partitions"],
            "count": folded.pop("omitted_partition_count", None),
            "cap": _caps_of(info).list_cap,
        }
        return folded

    @model_validator(mode="after")
    def _bounded(self) -> Self:
        omitted = self.omitted_partitions
        if not (self.partitions or omitted.shown):
            return self
        if "partition_count" not in self.model_fields_set:
            raise ValueError("a rank block that states partitions states no partition_count")
        if self.partition_count != len(self.partitions) + omitted.count:
            raise ValueError(
                f"partition_count is {self.partition_count}, not the {len(self.partitions)} "
                f"partitions shown and {omitted.count} omitted"
            )
        # Every partition holds a rank, so those omitted past the list hold one each at
        # least, and with every omitted partition listed the counts are the block's.
        listed = sum(partition.count for partition in (*self.partitions, *omitted.shown))
        unlisted = omitted.count - len(omitted.shown)
        if listed + unlisted > self.count or (not unlisted and listed != self.count):
            raise ValueError(
                f"the partitions' counts ({listed}, and {unlisted} unlisted) do not make the "
                f"block's {self.count}"
            )
        return self


class RankFacts(_BoundedFacts):
    """`entity_ranks` holds the ranks the digest shows, the head of each shown block in
    rank order, and counts every ranked entry; `kept_rank_count` counts those within
    `limit`; and `rank_blocks` states the blocks, one per period ranked when
    `per_period`, each naming its `time_period`, else one: the first period and the
    latest `period_cap - 1`, beside how many there are. `pooled_parties` is the rank's
    entry per pooled role, none when the rank sums nothing or no role pools two parties;
    each `count` is a maximum."""

    resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    aggregation: str | None = None
    window_start: str | None = None
    window_end: str | None = None
    periods_in_window: Bounded[str]
    overall_coverage_fraction: float
    entity_ranks: Bounded[EntityRank]
    per_period: Annotated[bool, Strict()]
    limit: ReadInteger | None = None
    private_parties: ReadKey = ()
    kept_rank_count: int = Field(ge=0)
    rank_blocks: Bounded[RankBlock]
    pooled_parties: Bounded[PooledParties] = Field(default_factory=_none)


class PeriodComparison(Facts):
    time_period: str
    left_value: float
    right_value: float
    delta: ReadNumber


class CompareFacts(_BoundedFacts):
    """`same_stat_var_cell_count` is how many compared periods pair one StatVar with
    itself (`stat_var_pairing`), `None` from a dfo-apis that does not state it."""

    stat_var: str
    left_stat_vars: Bounded[str]
    right_stat_vars: Bounded[str]
    same_stat_var_cell_count: int | None = Field(default=None, ge=0)
    left_entities: dict[str, str]
    right_entities: dict[str, str]
    left_resolved_unit: Unit = None
    right_resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    left_periods: Bounded[str]
    right_periods: Bounded[str]
    intersected_periods: Bounded[str]
    left_coverage_fraction: float
    right_coverage_fraction: float
    period_comparisons: Bounded[PeriodComparison]
    series_points: tuple[SeriesPoints[PeriodComparison], ...] = ()


class PeriodSum(Facts):
    time_period: str
    left_value: float
    right_value: float
    value: ReadNumber


class PeriodLeftOut(Facts):
    time_period: str
    side: Literal["left", "right"]
    value: float


class SumOfFacts(_BoundedFacts):
    """`same_stat_var_cell_count` is how many summed periods pair one StatVar with
    itself (`stat_var_pairing`), and `left_entities` and `right_entities` the entity
    columns each side was narrowed to, as `CompareFacts` states them. A dfo-apis that
    does not state them gives `None` and no entities."""

    stat_var: str
    left_stat_vars: Bounded[str]
    right_stat_vars: Bounded[str]
    same_stat_var_cell_count: int | None = Field(default=None, ge=0)
    left_entities: dict[str, str] = Field(default_factory=dict)
    right_entities: dict[str, str] = Field(default_factory=dict)
    unit: Unit = None
    warnings: tuple[str, ...] = ()
    left_periods: Bounded[str]
    right_periods: Bounded[str]
    intersected_periods: Bounded[str]
    left_coverage_fraction: float
    right_coverage_fraction: float
    period_sums: Bounded[PeriodSum]
    series_points: tuple[SeriesPoints[PeriodSum], ...] = ()
    left_out: Bounded[PeriodLeftOut]


class OneSidedPair(Facts):
    """A key under which one side alone reports periods: how many, and the first and
    the last of them."""

    key: KeyPairs
    period_count: int = Field(ge=1)
    first: str
    last: str

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.first > self.last or (self.period_count == 1) != (self.first == self.last):
            raise ValueError(
                f"{self.period_count} period(s) do not run from {self.first} to {self.last}"
            )
        return self


class PairedCell(Facts):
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

    `cells` holds the cells a digest shows, the `list_cap` largest by magnitude.
    `member_count` counts every paired member, those sharing no period included. Each
    list of what the result leaves out holds its first `named_cap` entries beside its
    count. `left_entities` and `right_entities` are the entity columns each side was
    narrowed to, and `same_stat_var_cell_count` how many cells pair one StatVar with
    itself, as `CompareFacts` states them.

    dfo-apis refuses a pairing in which no member shares a period
    (`ComparisonPeriodsDisjointError`), so a result holds at least one cell and
    one period on each side and in common. One that holds none, or states
    `cells` as anything but a list of keyed cells, does not parse.
    """

    stat_var: str
    data_side: Literal["left", "right"]
    left_stat_vars: Bounded[str]
    right_stat_vars: Bounded[str]
    same_stat_var_cell_count: int | None = Field(default=None, ge=0)
    left_entities: dict[str, str]
    right_entities: dict[str, str]
    unit: Unit = None
    left_resolved_unit: Unit = None
    right_resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    left_periods: Bounded[str]
    right_periods: Bounded[str]
    intersected_periods: Bounded[str]
    left_coverage_fraction: float
    right_coverage_fraction: float
    cells: Bounded[PairedCell]
    series_points: tuple[SeriesPoints[PairedCell], ...] = ()
    member_count: int = Field(ge=0)
    left_unmatched_keys: Bounded[KeyPairs]
    right_unmatched_keys: Bounded[KeyPairs]
    keys_without_shared_period: Bounded[KeyPairs]
    left_only_periods: Bounded[OneSidedPair]
    right_only_periods: Bounded[OneSidedPair]


class PeriodShare(Facts):
    time_period: str
    numerator_value: float
    denominator_value: float
    percent: ReadNumber
    key: ReadKey = ()


class _TwoSidedFacts(_BoundedFacts):
    """The fields `share_of` and `quotient_of` digests read alike. Each list of what
    the result leaves out holds its first `named_cap` entries beside its count: the
    keys with no match or no shared period, the (key, periods) pairs one side alone
    reports under a key the other side reports periods under, and the periods one side
    reports and the other does not (`numerator_unmatched_periods`,
    `denominator_unmatched_periods`)."""

    stat_var: str
    numerator_stat_var: str
    denominator_stat_var: str
    numerator_resolved_unit: Unit = None
    denominator_resolved_unit: Unit = None
    numerator_facet_selections: Bounded[FacetPick] = Field(default_factory=_none)
    denominator_facet_selections: Bounded[FacetPick] = Field(default_factory=_none)
    warnings: tuple[str, ...] = ()
    numerator_periods: Bounded[str]
    denominator_periods: Bounded[str]
    matched_periods: Bounded[str]
    numerator_coverage_fraction: float
    denominator_coverage_fraction: float
    unmatched_keys: Bounded[KeyPairs]
    keys_without_shared_period: Bounded[KeyPairs]
    numerator_only_periods: Bounded[OneSidedPair]
    denominator_only_periods: Bounded[OneSidedPair]
    numerator_unmatched_periods: Bounded[str]
    denominator_unmatched_periods: Bounded[str]
    key_count: int = Field(ge=0)
    numerator_pooled: Bounded[PooledParties] = Field(default_factory=_none)
    denominator_pooled: Bounded[PooledParties] = Field(default_factory=_none)


class KeyShareCount(Facts):
    """A key a keyed share_of shows, and how many shares it has in the whole result."""

    key: ReadKey
    count: int = Field(ge=1)


class ShareOfFacts(_TwoSidedFacts):
    """Keyed, `period_shares` holds the shares of the keys the digest shows, each key's
    whole up to `period_cap`, else its first, its largest and its latest up to
    `period_cap`, and `key_share_counts` states each of those keys with how many shares
    it has; un-keyed, the shares it shows, `key_share_counts` is empty, and
    `first_share` and `latest_share` are the first and the latest of all."""

    period_shares: Bounded[PeriodShare]
    series_points: tuple[SeriesPoints[PeriodShare], ...] = ()
    key_share_counts: tuple[KeyShareCount, ...]
    first_share: PeriodShare | None = None
    latest_share: PeriodShare | None = None


class PeriodQuotient(Facts):
    time_period: str
    numerator_value: float
    denominator_value: float
    quotient: ReadNumber
    key: ReadKey = ()


class QuotientOfFacts(_TwoSidedFacts):
    """The matched cells whose denominator sums to zero are stated as their count
    (`zero_denominator_cell_count`) and their periods, the first `named_cap` sorted
    (`zero_denominator_periods`) beside how many there are."""

    unit: Annotated[ComposedUnit, PlainValidator(_composed_unit)]
    period_quotients: Bounded[PeriodQuotient]
    series_points: tuple[SeriesPoints[PeriodQuotient], ...] = ()
    keys_with_zero_denominator: Bounded[KeyPairs]
    zero_denominator_cell_count: int = Field(ge=0)
    zero_denominator_periods: Bounded[str]


class MatchedKey(Facts):
    key: KeyPairs
    time_period: str
    left_value: ReadNumber
    right_value: ReadNumber


class JoinFacts(_BoundedFacts):
    """`matched_keys` holds the keys a digest shows, beside the count of every matched
    key."""

    left_resolved_unit: Unit = None
    right_resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    join_keys: Bounded[str]
    right_key_columns: Bounded[str]
    matched_keys: Bounded[MatchedKey]
    left_dropped_key_count: int
    right_dropped_key_count: int


class FilterRowSummary(Facts):
    row_key: KeyPairs
    value: ReadNumber
    unit: Unit = None


class FilterFacts(_BoundedFacts):
    """`kept_row_summaries` holds the rows a digest shows, beside the count of every
    kept row's summary."""

    total_row_count: int
    kept_row_count: int
    dropped_row_count: int
    kept_row_summaries: Bounded[FilterRowSummary]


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

# The facts model of each kind (`summary_kind`): a verb's, and `PairedFacts`.
FACTS_BY_KIND: Mapping[str, type[ResultFacts]] = {**FACTS_BY_VERB, PAIRED: PairedFacts}


# The bounded shape. Each facts model checks the cross-field facts its digest lines
# read, and changes nothing; spec-kit's `check_wire_summary` checks each cut list against
# its rule before any model reads it.


def _check_bounded(facts: _BoundedFacts) -> None:
    """Refuse `facts` unless the shares, quotients, pairs and sums hold what their
    counts imply."""
    if isinstance(facts, ShareOfFacts):
        _check_shares(facts)
    if isinstance(facts, QuotientOfFacts):
        _check_quotients(facts)
    if isinstance(facts, PairedFacts):
        _check_paired(facts)
    if (
        isinstance(facts, CompareFacts)
        and facts.period_comparisons.count != facts.intersected_periods.count
    ):
        raise ValueError("period_comparison_count is not the count of intersected_periods")
    if isinstance(facts, SumOfFacts):
        _check_sum_of(facts)
    if isinstance(facts, CompareFacts | SumOfFacts | PairedFacts):
        _check_stat_var_pairing(facts)


type SidedFacts = CompareFacts | SumOfFacts | PairedFacts


def cell_count(facts: SidedFacts) -> int:
    """The cells of a `compare` or `sum_of` result, paired or not: its compared or
    summed periods, or its (member, period) cells."""
    if isinstance(facts, CompareFacts):
        return facts.period_comparisons.count
    if isinstance(facts, SumOfFacts):
        return facts.period_sums.count
    return facts.cells.count


def stat_var_pairing(facts: SidedFacts) -> Literal["all", "none", "some"] | None:
    """Whether every cell of `facts` pairs one StatVar with itself, none does, or some
    do, read from the engine's `same_stat_var_cell_count` against `cell_count`. `None`
    when the result does not state the count. A result of no cells pairs none."""
    same = facts.same_stat_var_cell_count
    if same is None:
        return None
    if same == 0:
        return "none"
    return "all" if same == cell_count(facts) else "some"


def _check_stat_var_pairing(facts: SidedFacts) -> None:
    """Refuse a `same_stat_var_cell_count` past the result's cells, and one that pairs
    every cell with its own StatVar while the sides measure different numbers of
    StatVars: the cells then hold the same StatVars on both sides."""
    same, cells = facts.same_stat_var_cell_count, cell_count(facts)
    if same is None:
        return
    if same > cells:
        raise ValueError(f"same_stat_var_cell_count is {same}, more than the {cells} cell(s)")
    if stat_var_pairing(facts) == "all" and (
        facts.left_stat_vars.count != facts.right_stat_vars.count
    ):
        raise ValueError(
            f"every cell pairs one StatVar with itself, and the sides measure "
            f"{facts.left_stat_vars.count} and {facts.right_stat_vars.count} StatVars"
        )


def _check_sum_of(facts: SumOfFacts) -> None:
    """Refuse a `sum_of` whose counts differ from its periods: one sum per intersected
    period, and one left-out entry per period only one side reports, which number the
    periods of both sides less twice those they share."""
    shared = facts.intersected_periods.count
    if facts.period_sums.count != shared:
        raise ValueError("period_sum_count is not the count of intersected_periods")
    if facts.left_out.count != facts.left_periods.count + facts.right_periods.count - 2 * shared:
        raise ValueError("left_out_count is not the count of periods one side alone reports")


def _check_shares(facts: ShareOfFacts) -> None:
    """Keyed, the shares hold `min(key_count, list_cap)` keys, each as many shares as
    the rule shows of its `key_share_counts` count; un-keyed, the shares the rule
    shows, with the first and the latest of all beside them (`_check_first_latest`)."""
    shares = facts.period_shares
    if facts.key_count > shares.count:
        raise ValueError("key_count is more than period_share_count")
    held: dict[KeyPairs, int] = {}
    for share in shares.shown:
        held[share.key] = held.get(share.key, 0) + 1
    if any(share.key for share in shares.shown):
        if facts.first_share is not None or facts.latest_share is not None:
            raise ValueError("a keyed share_of states a first_share or latest_share")
        if len(held) != min(facts.key_count, facts.caps.list_cap):
            raise ValueError(f"period_shares shows {len(held)} of {facts.key_count} keys")
        stated = {entry.key: entry.count for entry in facts.key_share_counts}
        if len(stated) != len(facts.key_share_counts) or set(stated) != set(held):
            raise ValueError("the keys period_shares shows are not its key_share_counts")
        if any(held[key] != min(count, facts.caps.period_cap) for key, count in stated.items()):
            raise ValueError("a key period_shares shows holds other than its key_share_counts")
        return
    if facts.key_share_counts:
        raise ValueError("an un-keyed share_of states key_share_counts")
    if shares.count != facts.matched_periods.count:
        raise ValueError("period_share_count is not the count of matched_periods")
    if len(shares.shown) != min(shares.count, facts.caps.list_cap):
        raise ValueError(f"period_shares shows {len(shares.shown)} of {shares.count} shares")
    if len(held) != min(facts.key_count, 1):
        raise ValueError("an un-keyed share_of's key_count is not its one key")
    _check_first_latest(facts)


def _check_first_latest(facts: ShareOfFacts) -> None:
    """Refuse an un-keyed share_of's `first_share` and `latest_share` unless both are
    stated when it holds shares and neither when it holds none, each is of the first or
    the latest matched period, the first is no later than any shown share and the
    latest no earlier, and each is the shown share of its period when one is shown."""
    first, latest = facts.first_share, facts.latest_share
    if not facts.period_shares.count:
        if first is not None or latest is not None:
            raise ValueError("a share_of of no shares states a first_share or latest_share")
        return
    if first is None or latest is None:
        raise ValueError("an un-keyed share_of states no first_share or latest_share")
    # A period list keeps its first and latest periods however it is cut.
    matched = facts.matched_periods.shown
    if not matched or first.time_period != matched[0] or latest.time_period != matched[-1]:
        raise ValueError("first_share or latest_share is of a period other than the matched ones")
    shown = facts.period_shares.shown
    periods = [share.time_period for share in shown]
    if not first.time_period <= min(periods) <= max(periods) <= latest.time_period:
        raise ValueError("first_share is later, or latest_share earlier, than a shown share")
    for end in (first, latest):
        same = [share for share in shown if share.time_period == end.time_period]
        if same and same != [end]:
            raise ValueError(f"the share of {end.time_period} differs from the one shown")


def _check_quotients(facts: QuotientOfFacts) -> None:
    cells, periods = facts.zero_denominator_cell_count, facts.zero_denominator_periods
    if periods.count > cells or (cells and not periods.count):
        raise ValueError(
            f"{cells} zero-denominator cell(s) do not fall in {periods.count} "
            "zero-denominator period(s)"
        )
    if list(periods.shown) != sorted(periods.shown):
        raise ValueError("zero_denominator_periods is not sorted")
    keys = {quotient.key for quotient in facts.period_quotients.shown}
    if not len(keys) <= facts.key_count <= facts.period_quotients.count:
        raise ValueError("key_count does not fit the quotients")


def _check_paired(facts: PairedFacts) -> None:
    """Refuse a paired result unless it holds a cell and a period on each side and in
    common, `member_count` holds the members its shown cells name and those sharing
    no period, and `cell_count` a cell of each member that shares one."""
    cells, shared = facts.cells.count, facts.intersected_periods.count
    if not (cells and shared and facts.left_periods.count and facts.right_periods.count):
        raise ValueError("a paired result holds no cell, or no period on a side or in common")
    shown = len({cell.key for cell in facts.cells.shown})
    unshared = facts.keys_without_shared_period.count
    paired = facts.member_count - unshared
    if cells > facts.member_count * shared:
        raise ValueError(
            f"{cells} cell(s) are more than {facts.member_count} member(s) over {shared} "
            "intersected period(s)"
        )
    if paired < shown or cells < paired:
        raise ValueError(
            f"{facts.member_count} paired member(s), {unshared} sharing no period, do not "
            f"fit {cells} cell(s) of which {shown} member(s) are shown"
        )


type BlockRanks = Sequence[tuple[RankBlock, Sequence[EntityRank]]]


def ranks_by_block(facts: RankFacts) -> BlockRanks:
    """Each of `facts`' shown rank blocks beside the shown ranks it holds, in list
    order: every shown rank for a ranking overall, else those of the block's
    `time_period`. The ranks are grouped in one pass, so a check or a renderer that
    reads each block's ranks costs one pass over them however many periods there
    are."""
    blocks, ranks = facts.rank_blocks.shown, facts.entity_ranks.shown
    if not facts.per_period:
        return [(block, ranks) for block in blocks]
    by_period: dict[str | None, list[EntityRank]] = {}
    for rank in ranks:
        by_period.setdefault(rank.time_period, []).append(rank)
    return [(block, by_period.get(block.time_period, [])) for block in blocks]


def _check_ranks(facts: RankFacts, blocks: BlockRanks) -> None:
    """Refuse ranks unless `kept_rank_count` is at most the ranks counted, and the
    shown blocks' counts sum to at most it, and to it when every block is shown; no
    shown rank is past `limit`; there is one block of no `time_period` for a ranking
    overall, or one per distinct `time_period` per period; each block holds
    `min(count, list_cap)` of the shown ranks; and each ranking a block shows (the
    block, or each partition it shows) starts at rank 1 and never decreases, in list
    order."""
    kept, list_cap = facts.kept_rank_count, facts.caps.list_cap
    if kept > facts.entity_ranks.count:
        raise ValueError("kept_rank_count is more than entity_rank_count")
    if facts.limit is None and kept != facts.entity_ranks.count:
        raise ValueError("a ranking with no limit keeps every rank, and kept_rank_count does not")
    counted = sum(block.count for block, _ in blocks)
    if counted > kept or (facts.rank_blocks.complete and counted != kept):
        raise ValueError("the rank blocks do not count kept_rank_count ranks")
    shown = facts.entity_ranks.shown
    if facts.limit is not None and any(rank.rank > facts.limit for rank in shown):
        raise ValueError(f"entity_ranks holds a rank past the limit of {facts.limit}")
    if not facts.per_period:
        if facts.rank_blocks.count != 1 or blocks[0][0].time_period is not None:
            raise ValueError("a ranking overall states one rank block, of no time_period")
    else:
        periods = [block.time_period for block, _ in blocks]
        if None in periods or len(set(periods)) != len(periods):
            raise ValueError("a ranking per period states one rank block per time_period")
    for block, ranks in blocks:
        if len(ranks) != min(block.count, list_cap):
            raise ValueError(
                f"entity_ranks of {block.time_period} shows {len(ranks)} of {block.count}"
            )
        _check_heads(block, ranks)
    if sum(min(block.count, list_cap) for block, _ in blocks) != len(shown):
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
    partitions for a call ranked within none, or none for a call ranked within some.
    `partition_by` is `None` when unknown. Which partitions and ranks a block shows is
    spec-kit's check (`check_wire_summary`).

    Raises:
        ValueError: The blocks do not fit a call ranked within `partition_by`.
    """
    if partition_by is None:
        return
    for block, _ in blocks:
        stated = bool(block.partitions or block.omitted_partitions.shown)
        if partition_by and block.count and not stated:
            raise ValueError("a rank block of a partitioned call states no partitions")
        if not partition_by and stated:
            raise ValueError("a rank block of a call with no partition_by states partitions")


# Reading a summary: bounded by the shared rule when it is full, then its stamps, and
# its result folded into the facts model of its kind.


def refusal(
    loc: tuple[str | int, ...], message: str, value: object, *, code: str | None = None
) -> ValidationError:
    """The refusal of `message` at `loc`; `code`, spec-kit's reason, rides in its context."""
    context = {"message": message} if code is None else {"message": message, "code": code}
    return ValidationError.from_exception_data(
        "VerbSummary",
        [
            InitErrorDetails(
                type=PydanticCustomError("malformed_summary", "{message}", context),
                loc=loc,
                input=value,
            )
        ],
    )
