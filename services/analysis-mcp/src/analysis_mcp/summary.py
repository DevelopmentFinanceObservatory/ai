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
before any entry is read into a model (`reduce_result`): each list holds the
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
from collections.abc import Callable, Mapping, Sequence, Sized
from typing import Annotated, Any, Literal, cast, get_args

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


# The reduction: every list of a result that grows with rows or keys cut to the
# entries a digest shows, with the count of the whole list beside it. Each reducer
# reads a result's JSON, or the keyword arguments a facts model is built from, whose
# entries are then models, and keeps a count the result already states, so a
# reduced result reduces to itself.


def _field(entry: Any, name: str) -> Any:
    """The field `name` of `entry`, a JSON object or a model."""
    return entry[name] if isinstance(entry, Mapping) else getattr(entry, name)


def _pairs(key: object) -> KeyPairs:
    """A key's `(column, value)` pairs, from JSON lists or tuples alike."""
    return tuple((str(column), str(value)) for column, value in cast("Sequence[Any]", key))


def _listed(data: Mapping[str, Any], name: str) -> list[Any]:
    value = data.get(name, ())
    if not isinstance(value, list | tuple):
        raise TypeError(f"{name} is not a list")
    return list(value)


def _count(data: Mapping[str, Any], name: str, entries: Sized) -> int:
    """The count `data` states under `name`, else the length of `entries`."""
    stated = data.get(name)
    return len(entries) if stated is None else stated


def _by_magnitude(
    data: Mapping[str, Any], *, entries: str, count: str, magnitude: Callable[[Any], float]
) -> dict[str, Any]:
    listed = _listed(data, entries)
    return {
        **data,
        entries: list(capped(listed, magnitude=magnitude)),
        count: _count(data, count, listed),
    }


def _head(data: Mapping[str, Any], *, entries: str, count: str, cap: int) -> dict[str, Any]:
    listed = _listed(data, entries)
    return {**data, entries: listed[:cap], count: _count(data, count, listed)}


def _reduce_aggregate(data: Mapping[str, Any]) -> dict[str, Any]:
    return _by_magnitude(
        data,
        entries="group_summaries",
        count="group_summary_count",
        magnitude=lambda entry: _field(entry, "value"),
    )


def _reduce_growth(data: Mapping[str, Any]) -> dict[str, Any]:
    return _by_magnitude(
        data,
        entries="entity_growths",
        count="entity_growth_count",
        magnitude=lambda entry: _field(entry, "growth_rate"),
    )


def _reduce_compare(data: Mapping[str, Any]) -> dict[str, Any]:
    return _by_magnitude(
        data,
        entries="period_comparisons",
        count="period_comparison_count",
        magnitude=lambda entry: _field(entry, "delta"),
    )


def _reduce_sum_of(data: Mapping[str, Any]) -> dict[str, Any]:
    data = _by_magnitude(
        data,
        entries="period_sums",
        count="period_sum_count",
        magnitude=lambda entry: _field(entry, "value"),
    )
    return _head(data, entries="left_out", count="left_out_count", cap=LIST_CAP)


def _reduce_join(data: Mapping[str, Any]) -> dict[str, Any]:
    return _by_magnitude(
        data,
        entries="matched_keys",
        count="matched_key_count",
        magnitude=lambda entry: max(
            abs(_field(entry, "left_value")), abs(_field(entry, "right_value"))
        ),
    )


def _reduce_filter(data: Mapping[str, Any]) -> dict[str, Any]:
    return _by_magnitude(
        data,
        entries="kept_row_summaries",
        count="kept_row_summary_count",
        magnitude=lambda entry: _field(entry, "value"),
    )


def _one_sided_pairs(
    data: Mapping[str, Any], *, entries: str, count: str, other: str
) -> dict[str, Any]:
    """`entries`, each (key, periods) one side alone reports under a key, cut to
    the periods the `other` side reports under some key, those left with none
    dropped, then to the first `NAMED_CAP`."""
    reported = set(_listed(data, other))
    pairs = [
        [key, kept]
        for key, periods in _listed(data, entries)
        if (kept := [period for period in periods if period in reported])
    ]
    return {**data, entries: pairs[:NAMED_CAP], count: _count(data, count, pairs)}


def _reduce_two_sided(data: Mapping[str, Any]) -> dict[str, Any]:
    """The lists of what `share_of` and `quotient_of` leave out."""
    data = _head(data, entries="unmatched_keys", count="unmatched_key_count", cap=NAMED_CAP)
    data = _head(
        data,
        entries="keys_without_shared_period",
        count="key_without_shared_period_count",
        cap=NAMED_CAP,
    )
    data = _one_sided_pairs(
        data,
        entries="numerator_only_periods",
        count="numerator_only_key_count",
        other="denominator_periods",
    )
    return _one_sided_pairs(
        data,
        entries="denominator_only_periods",
        count="denominator_only_key_count",
        other="numerator_periods",
    )


def _key_count(data: Mapping[str, Any], entries: Sequence[object]) -> int:
    return _count(data, "key_count", {_pairs(_field(entry, "key")) for entry in entries})


def _reduce_share_of(data: Mapping[str, Any]) -> dict[str, Any]:
    """Keyed, the shares of the `LIST_CAP` keys whose largest share is largest, every
    period of each; un-keyed, the `LIST_CAP` largest shares, with the first and the
    latest share beside them."""
    data = _reduce_two_sided(data)
    shares = _listed(data, "period_shares")
    reduced = {
        **data,
        "period_share_count": _count(data, "period_share_count", shares),
        "key_count": _key_count(data, shares),
    }
    if any(_field(share, "key") for share in shares):
        largest: dict[KeyPairs, float] = {}
        for share in shares:
            key = _pairs(_field(share, "key"))
            largest[key] = max(largest.get(key, 0.0), abs(_field(share, "percent")))
        shown = set(capped(list(largest), magnitude=largest.__getitem__))
        reduced["period_shares"] = [
            share for share in shares if _pairs(_field(share, "key")) in shown
        ]
        return reduced
    reduced["period_shares"] = list(capped(shares, magnitude=lambda s: _field(s, "percent")))
    if shares and data.get("first_share") is None:
        reduced |= {"first_share": shares[0], "latest_share": shares[-1]}
    return reduced


def _reduce_quotient_of(data: Mapping[str, Any]) -> dict[str, Any]:
    """The `LIST_CAP` largest quotients over every (key, period), and the zero-denominator
    cells as their count and the first `NAMED_CAP` of their sorted periods."""
    data = _reduce_two_sided(data)
    data = _head(
        data,
        entries="keys_with_zero_denominator",
        count="key_with_zero_denominator_count",
        cap=NAMED_CAP,
    )
    quotients = _listed(data, "period_quotients")
    cells = _listed(data, "zero_denominator_cells")
    periods = sorted({_field(cell, "time_period") for cell in cells})
    reduced = {key: value for key, value in data.items() if key != "zero_denominator_cells"}
    return {
        **reduced,
        "period_quotients": list(capped(quotients, magnitude=lambda q: _field(q, "quotient"))),
        "period_quotient_count": _count(data, "period_quotient_count", quotients),
        "key_count": _key_count(data, quotients),
        "zero_denominator_cell_count": _count(data, "zero_denominator_cell_count", cells),
        "zero_denominator_periods": (
            periods[:NAMED_CAP]
            if data.get("zero_denominator_periods") is None
            else data["zero_denominator_periods"]
        ),
        "zero_denominator_period_count": _count(data, "zero_denominator_period_count", periods),
    }


def _key_json(key: KeyPairs) -> list[list[str]]:
    return [list(pair) for pair in key]


def _rank_block(
    entries: Sequence[tuple[int, Any]], *, period: str | None, partition_by: Sequence[str]
) -> tuple[dict[str, Any], list[int], set[tuple[str, str]]]:
    """One rank block's facts, the positions of the entries it shows, and the key
    pairs its omitted partitions name. Unpartitioned, a block shows its first
    `LIST_CAP` entries; partitioned, the entries `preview_counts` shares across
    partitions, and names the first `LIST_CAP` partitions it omits."""
    block: dict[str, Any] = {"time_period": period, "count": len(entries)}
    if not partition_by:
        return block, [position for position, _ in entries[:LIST_CAP]], set()
    within = frozenset(partition_by)
    groups: dict[KeyPairs, list[int]] = {}
    for position, entry in entries:
        key = tuple(pair for pair in _pairs(_field(entry, "entity_key")) if pair[0] in within)
        groups.setdefault(key, []).append(position)
    counts = preview_counts([len(group) for group in groups.values()], LIST_CAP)
    shown: list[int] = []
    partitions: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    for (key, group), count in zip(groups.items(), counts, strict=True):
        if count:
            shown.extend(group[:count])
            partitions.append({"key": _key_json(key), "count": len(group)})
        else:
            omitted.append({"key": _key_json(key), "count": len(group)})
    named = {tuple(pair) for partition in omitted[:LIST_CAP] for pair in partition["key"]}
    block |= {
        "partition_count": len(groups),
        "partitions": partitions,
        "omitted_partitions": omitted[:LIST_CAP],
        "omitted_partition_count": len(omitted),
    }
    return block, shown, cast("set[tuple[str, str]]", named)


def _reduce_rank(data: Mapping[str, Any], *, partition_by: Sequence[str]) -> dict[str, Any]:
    """The ranks within `limit`, one block per period when ranked per period and one
    block otherwise (`_rank_block`), the entries the blocks show kept in list order,
    and the private parties among the pairs they name. A result stating its blocks
    is reduced already."""
    if data.get("rank_blocks") is not None:
        return dict(data)
    ranks = _listed(data, "entity_ranks")
    limit = data.get("limit")
    kept = [
        (position, entry)
        for position, entry in enumerate(ranks)
        if limit is None or _field(entry, "rank") <= limit
    ]
    # Ranked overall, one block holds every rank within the limit, if none.
    by_period: dict[str | None, list[tuple[int, Any]]] = (
        {} if data.get("per_period") else {None: []}
    )
    for position, entry in kept:
        period = _field(entry, "time_period") if data.get("per_period") else None
        by_period.setdefault(period, []).append((position, entry))
    blocks: list[dict[str, Any]] = []
    shown: set[int] = set()
    named: set[tuple[str, str]] = set()
    for period, entries in by_period.items():
        block, positions, omitted = _rank_block(entries, period=period, partition_by=partition_by)
        blocks.append(block)
        shown.update(positions)
        named |= omitted
    shown_ranks = [entry for position, entry in enumerate(ranks) if position in shown]
    named |= {pair for entry in shown_ranks for pair in _pairs(_field(entry, "entity_key"))}
    return {
        **data,
        "entity_ranks": shown_ranks,
        "entity_rank_count": len(ranks),
        "kept_rank_count": len(kept),
        "rank_blocks": blocks,
        "private_parties": [
            party for party in _listed(data, "private_parties") if _pairs([party])[0] in named
        ],
    }


_REDUCERS: Mapping[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "aggregate": _reduce_aggregate,
    "growth": _reduce_growth,
    "compare": _reduce_compare,
    "sum_of": _reduce_sum_of,
    "share_of": _reduce_share_of,
    "quotient_of": _reduce_quotient_of,
    "join": _reduce_join,
    "filter": _reduce_filter,
}


def reduce_result(
    verb: str, result: Mapping[str, Any], *, partition_by: Sequence[str] = ()
) -> dict[str, Any]:
    """`result`, the facts of a `verb` call as JSON, with every list a digest
    caps cut to the entries it shows and the count of the whole list beside it.
    `partition_by` is a `rank` call's own parameter. Reducing a reduced result
    gives it back.

    Raises:
        KeyError: `verb` has no reducer.
        TypeError, ValueError: A list or an entry is not of its verb's shape.
    """
    if verb == "rank":
        return _reduce_rank(result, partition_by=partition_by)
    return _REDUCERS[verb](result)


def reduce_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """`summary`, a verb call's summary as JSON, with its `result` reduced
    (`reduce_result`) and stamped with `LIST_CAP` under `LIST_CAP_STAMP`: the
    bounded summary dfo-apis states. Reducing a reduced summary gives it back.

    Raises:
        KeyError: The summary names a verb with no reducer.
        TypeError, ValueError: Its result is not of its verb's shape.
    """
    parameters = summary.get("parameters") or {}
    result = reduce_result(
        str(summary.get("verb")),
        summary["result"],
        partition_by=tuple(parameters.get("partition_by", ())),
    )
    return {**summary, "result": result, LIST_CAP_STAMP: LIST_CAP}


def _reduced(reduce: Callable[[Mapping[str, Any]], dict[str, Any]], data: object) -> object:
    """`data`, the input of a facts model, reduced, or as given when it is no object,
    for the model to refuse. A list or entry of the wrong shape raises `ValueError`,
    so validation reports it."""
    if not isinstance(data, Mapping):
        return data
    try:
        return reduce(cast("Mapping[str, Any]", data))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"the result's lists are not of its verb's shape: {exc}") from exc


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
    group_summary_count: int = Field(ge=0)
    period_label: str | None = None
    pooled_parties: tuple[PooledParties, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _reduce(cls, data: object) -> object:
        return _reduced(_reduce_aggregate, data)


class EntityGrowth(_Facts):
    entity_key: KeyPairs
    value_start: float
    value_end: float
    growth_rate: float


class GrowthFacts(_Facts):
    resolved_unit: Unit = None
    warnings: tuple[str, ...] = ()
    entity_growths: tuple[EntityGrowth, ...]
    entity_growth_count: int = Field(ge=0)
    change: Literal["relative", "absolute"]

    @model_validator(mode="before")
    @classmethod
    def _reduce(cls, data: object) -> object:
        return _reduced(_reduce_growth, data)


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

    @model_validator(mode="before")
    @classmethod
    def _reduce(cls, data: object, info: ValidationInfo) -> object:
        partition_by = (info.context or {}).get("partition_by")
        if partition_by is None:
            return data
        return _reduced(lambda facts: _reduce_rank(facts, partition_by=partition_by), data)


def reduced_rank(result: RankFacts, *, partition_by: Sequence[str]) -> RankFacts:
    """`result` reduced for a call ranked within `partition_by`, or `result` when it
    is reduced already."""
    if result.rank_blocks is not None:
        return result
    reduced = _reduce_rank(dict(result), partition_by=partition_by)
    return result.model_copy(
        update={
            "entity_ranks": tuple(reduced["entity_ranks"]),
            "entity_rank_count": reduced["entity_rank_count"],
            "kept_rank_count": reduced["kept_rank_count"],
            "rank_blocks": tuple(
                RankBlock.model_validate(block) for block in reduced["rank_blocks"]
            ),
            "private_parties": tuple(reduced["private_parties"]),
        }
    )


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
    period_comparison_count: int = Field(ge=0)

    @model_validator(mode="before")
    @classmethod
    def _reduce(cls, data: object) -> object:
        return _reduced(_reduce_compare, data)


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
    period_sum_count: int = Field(ge=0)
    left_out: tuple[PeriodLeftOut, ...] = ()
    left_out_count: int = Field(ge=0)

    @model_validator(mode="before")
    @classmethod
    def _reduce(cls, data: object) -> object:
        return _reduced(_reduce_sum_of, data)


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


class ShareOfFacts(_TwoSidedFacts):
    """Keyed, `period_shares` holds every share of the keys the digest shows; un-keyed,
    the shares it shows, and `first_share` and `latest_share` the first and the
    latest of all."""

    period_shares: tuple[PeriodShare, ...]
    period_share_count: int = Field(ge=0)
    first_share: PeriodShare | None = None
    latest_share: PeriodShare | None = None

    @model_validator(mode="before")
    @classmethod
    def _reduce(cls, data: object) -> object:
        return _reduced(_reduce_share_of, data)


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
    (`zero_denominator_periods`) beside how many there are."""

    unit: Annotated[ComposedUnit, PlainValidator(_composed_unit)]
    period_quotients: tuple[PeriodQuotient, ...]
    period_quotient_count: int = Field(ge=0)
    keys_with_zero_denominator: tuple[KeyPairs, ...] = ()
    key_with_zero_denominator_count: int = Field(ge=0)
    zero_denominator_cell_count: int = Field(ge=0)
    zero_denominator_periods: tuple[str, ...] = ()
    zero_denominator_period_count: int = Field(ge=0)

    @model_validator(mode="before")
    @classmethod
    def _reduce(cls, data: object) -> object:
        return _reduced(_reduce_quotient_of, data)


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
    matched_key_count: int = Field(ge=0)
    left_dropped_key_count: int
    right_dropped_key_count: int

    @model_validator(mode="before")
    @classmethod
    def _reduce(cls, data: object) -> object:
        return _reduced(_reduce_join, data)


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
    kept_row_summary_count: int = Field(ge=0)

    @model_validator(mode="before")
    @classmethod
    def _reduce(cls, data: object) -> object:
        return _reduced(_reduce_filter, data)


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
        verb = str(summary.get("verb"))
        if verb not in _CALL_BY_VERB:
            raise KeyError(verb)
        parameters = summary.get("parameters", {})
        paired = verb in _PAIRED_VERBS and isinstance(parameters, Mapping) and parameters.get("on")
        partition_by = parameters.get("partition_by", ()) if isinstance(parameters, Mapping) else ()
        call = (_PAIRED_CALL if paired else _CALL_BY_VERB[verb]).model_validate(
            {"result": summary.get("result"), "parameters": parameters},
            context={"partition_by": partition_by},
        )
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
