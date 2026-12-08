"""The digest of a `rank` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

from common.reading.figures import (
    Printed,
    UnitReading,
    printed_operands,
    printed_share,
    unit_reading,
)
from common.reading.role_nouns import role_nouns
from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_analysis_engine.unit_refs import RELATIVE_CHANGE_UNIT
from dfo_client_contract.analysis_summary import LIST_CAP

from analysis_mcp.digest.shared import (
    column_nouns,
    counted,
    counts_only,
    finish_sections,
    key_text,
    printed_values,
    result_warnings_block,
    span_text,
    unit_of,
    whole_ranking_kept,
)
from analysis_mcp.summary.models import (
    BlockRanks,
    Bounded,
    EntityRank,
    KeyPairs,
    PooledParties,
    RankBlock,
    RankFacts,
    RankTotals,
    check_rank_blocks,
    ranks_by_block,
)

_ENTRIES = ("entry", "entries")
# A coverage fraction reads as a per cent of the data: 0.0412 is 4.12%, 0.9999 is 99.9%.
_FRACTION = unit_reading(RELATIVE_CHANGE_UNIT)


def _pooled_sentence(pooled: Bounded[PooledParties]) -> str:
    """`Each value adds up to 3 recipients.`: the most parties of each role a rank's
    value pools; empty when no entry is shown."""
    parts = [f"{entry.count} {role_nouns(entry.role)[1]}" for entry in pooled.shown]
    return f"Each value adds up to {' and '.join(parts)}." if parts else ""


def _nouns(rank_by: Sequence[str]) -> tuple[str, str]:
    return column_nouns(rank_by[0]) if len(rank_by) == 1 else _ENTRIES


def _window_text(result: RankFacts) -> str:
    """`2024`, or `summed over 2020 to 2024` for a value reduced over several periods."""
    start, end = result.window_start, result.window_end
    if start is None or end is None:
        return ""
    if start == end:
        return start
    reduced = {"sum": "summed", "mean": "averaged"}.get(result.aggregation or "", "")
    return f"{reduced} over {span_text(start, end)}" if reduced else span_text(start, end)


class _Totals(NamedTuple):
    """A block's kept and ranked totals, exact and as its totals line prints them;
    None where the block states none."""

    kept_value: float | None
    ranked_value: float | None
    kept: Printed | None
    ranked: Printed | None


def _printed_totals(totals: RankTotals, *, kept: int, unit: UnitReading) -> _Totals:
    """The kept and ranked totals of a block keeping `kept` ranks, from the exact sums
    the block states.

    The two print together as one set of operands (`printed_operands`), so a kept total
    no larger than the ranked one never prints larger. A sum of the printed ranks could:
    US$14.2, 2.15 and 1.70 billion add to US$18.1 billion, past a US$18.0 billion whole.
    When every rank is kept, the two totals are one: a missing kept total reads as the
    ranked one, and the ranked total prints as the kept total does.
    """
    every_kept = totals.ranked_count is not None and totals.ranked_count <= kept
    kept_value = totals.kept_total
    if kept_value is None and every_kept:
        kept_value = totals.ranked_total
    ranked_value = totals.ranked_total
    if every_kept and kept_value is not None:
        ranked_value = kept_value if ranked_value is not None else None
    stated = [value for value in (kept_value, ranked_value) if value is not None]
    figures = iter(printed_operands(stated, unit=unit).operands)
    kept_figure = next(figures) if kept_value is not None else None
    ranked_figure = next(figures) if ranked_value is not None else None
    return _Totals(kept_value, ranked_value, kept_figure, ranked_figure)


def _shares_of(
    values: Sequence[float], whole: float | None, *, unit: UnitReading
) -> tuple[str, ...] | None:
    """Each of `values` as a per cent of `whole`, from the exact values
    (`printed_share`); None when `whole` is None or zero, or a value is no finite
    number."""
    if not whole:
        return None
    shares = [printed_share(value, whole, unit=unit) for value in values]
    if any(share.amount is None for share in shares):
        return None
    return tuple(share.text for share in shares)


def _rank_lines(
    ranks: Sequence[EntityRank],
    values: Mapping[float, Printed],
    *,
    whole: float | None,
    unit: UnitReading,
    private: frozenset[tuple[str, str]],
    within: frozenset[str] = frozenset(),
) -> list[str]:
    """One line per rank, `n. Label: figure (share)`, each value as `values` prints it,
    and its share of `whole`, the exact ranked total, when the block's shares read as
    shares of the whole (`RankTotals.shares_read`)."""
    shares = _shares_of([rank.value for rank in ranks], whole, unit=unit)
    lines = []
    for at, rank in enumerate(ranks):
        own = tuple(pair for pair in rank.entity_key if pair[0] not in within)
        line = f"  {rank.rank}. {key_text(own, private=private)}: {values[rank.value].text}"
        if shares:
            line += f" ({shares[at]})"
        lines.append(line)
    return lines


def _listed(
    ranks: Sequence[EntityRank], totals: RankTotals, *, kept: int, unit: UnitReading
) -> tuple[dict[float, Printed], _Totals]:
    """`ranks` printed, and the block's totals as they print beside every line."""
    values = printed_values([rank.value for rank in ranks], unit=unit)
    return values, _printed_totals(totals, kept=kept, unit=unit)


def _whole(totals: RankTotals, figures: _Totals) -> float | None:
    """The exact total each rank's share divides by, or None when shares do not read."""
    return figures.ranked_value if totals.shares_read else None


def _totals_line(
    totals: RankTotals,
    figures: _Totals,
    *,
    kept: int,
    nouns: tuple[str, str],
    shown: int | None = None,
) -> str:
    """What the kept ranks and every rank add up to: `These 10 total US$2.72 billion, 76.4%
    of the US$3.56 billion total across all 74 providers.`, or, with a negative rank,
    each total and how many are negative. The share is the exact kept total over the
    exact ranked total (`printed_share`). With one total stated, the line states it alone;
    empty when the block states neither. When `shown`, the lines printed above, are
    fewer than the kept ranks, the kept total names them as kept (`The 25 kept`, or
    `All 141 recipients` when every rank is kept), since "these" would read as the
    lines above."""
    every_kept = totals.ranked_count is None or totals.ranked_count <= kept
    if shown is None or shown >= kept:
        subject = f"These {kept:,}"
    else:
        every = totals.ranked_count is not None and totals.ranked_count <= kept
        subject = f"All {counted(kept, nouns)}" if every else f"The {kept:,} kept"
    these = f"{subject} total {figures.kept.text}" if figures.kept is not None else ""
    ranked = figures.ranked
    if ranked is None or every_kept:
        return f"{these}." if these else ""
    every = counted(totals.ranked_count, nouns)
    kept_value, ranked_value = figures.kept_value, figures.ranked_value
    if kept_value is not None and ranked_value and totals.shares_read:
        part = printed_share(kept_value, ranked_value, unit=ranked.unit).text
        return f"{these}, {part} of the {ranked.text} total across all {every}."
    negative = totals.negative_count or 0
    net = f" net, {negative:,} of them negative" if negative else ""
    every_line = f"All {every} total {ranked.text}{net}."
    return f"{these}. {every_line}" if these else every_line


def _heading(
    result: RankFacts, *, nouns: tuple[str, str], ascending: bool, shown: int | None = None
) -> str:
    """The ranking's opening sentence: `Top 10 of 74 providers, 2024:`, or with no limit
    `74 providers in rank order, 2024:`. It counts what prints under it: with `shown`
    lines fewer than the kept ranks, `Top 20 of 141 recipients, 2024:`."""
    window = _window_text(result)
    tail = f", {window}" if window else ""
    ranked = result.entity_ranks.count
    end = "Bottom" if ascending else "Top"
    if shown is not None and shown < result.kept_rank_count:
        return f"{end} {shown:,} of {counted(ranked, nouns)}{tail}:"
    if result.limit is not None:
        return f"{end} {result.kept_rank_count:,} of {counted(ranked, nouns)}{tail}:"
    order = "lowest first" if ascending else "in rank order"
    return f"{counted(ranked, nouns)} {order}{tail}:"


def _partitioned_heading(
    result: RankFacts, *, partition_by: Sequence[str], nouns: tuple[str, str], ascending: bool
) -> str:
    """`Top 5 providers within each recipient, 2024:`: a ranking within partitions, its
    limit applying to each."""
    window = _window_text(result)
    tail = f", {window}" if window else ""
    within = f"within each {joined_columns(partition_by)}"
    if result.limit is not None:
        end = "Bottom" if ascending else "Top"
        return f"{end} {result.limit:,} {nouns[1]} {within}{tail}:"
    order = "lowest first" if ascending else "in rank order"
    return f"{nouns[1][:1].upper()}{nouns[1][1:]} {order} {within}{tail}:"


def _shown_sentence(shown: int, kept: int, *, ranked: int | None, nouns: tuple[str, str]) -> str:
    """What a ranking whose kept ranks outrun the lines a digest prints leaves to the
    data, the heading above it having counted the lines: `The data holds the other 121
    recipients, in rank order.`, or, when a limit kept fewer than were `ranked`, `The
    data holds the next 5 providers the limit kept, in rank order.` Empty when every
    kept rank shows."""
    if shown >= kept:
        return ""
    rest = counted(kept - shown, nouns)
    if ranked is not None and ranked > kept:
        return f"The data holds the next {rest} the limit kept, in rank order."
    return f"The data holds the other {rest}, in rank order."


def _single_block(
    result: RankFacts,
    block: RankBlock,
    ranks: Sequence[EntityRank],
    *,
    nouns: tuple[str, str],
    unit: UnitReading,
    private: frozenset[tuple[str, str]],
    ascending: bool,
) -> list[str]:
    values, figures = _listed(ranks, block, kept=block.count, unit=unit)
    lines = _rank_lines(ranks, values, whole=_whole(block, figures), unit=unit, private=private)
    keep_lines = not counts_only() or (
        result.limit is not None
        and len(ranks) == block.count
        and whole_ranking_kept(block.count, lines)
    )
    shown = len(ranks) if keep_lines else None
    sections = [_heading(result, nouns=nouns, ascending=ascending, shown=shown)]
    if not keep_lines:
        sections[0] = f"{sections[0].removesuffix(':')}."
        figures = _printed_totals(block, kept=block.count, unit=unit)
    else:
        sections.extend(lines)
        if rest := _shown_sentence(
            len(ranks), block.count, ranked=result.entity_ranks.count, nouns=nouns
        ):
            sections.append(f"  {rest}")
    if totals := _totals_line(block, figures, kept=block.count, nouns=nouns, shown=shown):
        sections.append(f"  {totals}")
    return sections


def _partitioned_block(
    ranks: Sequence[EntityRank],
    block: RankBlock,
    *,
    partition_by: Sequence[str],
    nouns: tuple[str, str],
    unit: UnitReading,
    private: frozenset[tuple[str, str]],
) -> list[str]:
    """`block`, ranked within the partitions `partition_by` names: one heading per
    partition with its shown ranks under it, the `LIST_CAP` lines shared across
    partitions. A block with more partitions than the summary lists prints none of
    them: it counts the ranks across the partitions, which are (partition, entity)
    pairs and not distinct entities, and names the next move. A caller asking for
    counts gets the partition count alone."""
    within = frozenset(partition_by)
    groups: dict[KeyPairs, list[EntityRank]] = {}
    for rank in ranks:
        key = tuple(pair for pair in rank.entity_key if pair[0] in within)
        groups.setdefault(key, []).append(rank)
    partition_nouns = _nouns(partition_by)
    if counts_only():
        return [f"{counted(block.partition_count, partition_nouns)}."]
    if _partitions_past_cap(block):
        return [
            f"{counted(block.count, ('rank', 'ranks'))} across "
            f"{counted(block.partition_count, partition_nouns)}, too many to list here. "
            f"Filter the {partition_nouns[1]} to the ones wanted, "
            "or chart the ranking as a table."
        ]
    lines = [f"{counted(block.partition_count, partition_nouns)}:"]
    for partition in block.partitions:
        group = groups.get(partition.key, [])
        heading = key_text(partition.key, private=private)
        shown = f", {len(group)} of {partition.count} shown" if len(group) < partition.count else ""
        lines.append(f"  {heading}{shown}:")
        values, figures = _listed(group, partition, kept=partition.count, unit=unit)
        lines.extend(
            "  " + line
            for line in _rank_lines(
                group,
                values,
                whole=_whole(partition, figures),
                unit=unit,
                private=private,
                within=within,
            )
        )
        if totals := _totals_line(partition, figures, kept=partition.count, nouns=nouns):
            lines.append(f"    {totals}")
    return lines


def _partitions_past_cap(block: RankBlock) -> bool:
    """Whether `block` ranks within more partitions than its summary lists."""
    return block.omitted_partitions.count > 0


def _per_period(
    result: RankFacts,
    blocks: BlockRanks,
    *,
    nouns: tuple[str, str],
    unit: UnitReading,
    private: frozenset[tuple[str, str]],
    partition_by: Sequence[str],
    ascending: bool,
) -> list[str]:
    """A ranking per period: one block per period headed `2023, top 10 of 74
    providers:`, its lines two spaces in. A ranking over more periods, or more lines,
    than a digest shows prints its latest period's block alone, headed `Top 10 of 74
    providers:`, after the count of periods."""
    periods = result.periods_in_window
    end = "bottom" if ascending else "top"
    if not blocks:
        return [f"No {nouns[1]} were ranked."]
    span = span_text(periods.shown[0], periods.shown[-1]) if periods.shown else ""
    shown_blocks = list(blocks)
    lines = []
    latest_only = not result.rank_blocks.complete or len(result.entity_ranks.shown) > LIST_CAP
    if latest_only:
        shown_blocks = shown_blocks[-1:]
        latest = shown_blocks[0][0].time_period
        lines.append(
            f"Ranked in each of {counted(periods.count, ('period', 'periods'))}, {span}. "
            f"The latest, {latest}:"
        )
    else:
        lines.append(f"Ranked in each period, {span}:")
    for block, ranks in shown_blocks:
        # The latest block alone follows a heading that names its period, and a
        # partitioned block counts its ranks per partition.
        of = f" of {block.ranked_count:,}" if block.ranked_count is not None else ""
        # The head counts the lines printed under it, the kept ranks when it prints none.
        count = block.count if counts_only() else min(len(ranks), block.count)
        head = "" if partition_by else f"{end} {count:,}{of} {nouns[count != 1]}"
        if latest_only:
            head = head[:1].upper() + head[1:]
        else:
            head = f"{block.time_period}, {head}" if head else block.time_period
        if head:
            lines.append(f"{head}." if counts_only() and not partition_by else f"{head}:")
        if partition_by:
            lines.extend(
                "  " + line
                for line in _partitioned_block(
                    ranks,
                    block,
                    partition_by=partition_by,
                    nouns=nouns,
                    unit=unit,
                    private=private,
                )
            )
            continue
        if counts_only():
            figures = _printed_totals(block, kept=block.count, unit=unit)
        else:
            values, figures = _listed(ranks, block, kept=block.count, unit=unit)
            # `_rank_lines` indents each line under the block's head.
            lines.extend(
                _rank_lines(ranks, values, whole=_whole(block, figures), unit=unit, private=private)
            )
            if rest := _shown_sentence(
                len(ranks), block.count, ranked=block.ranked_count, nouns=nouns
            ):
                lines.append(f"  {rest}")
        shown = None if counts_only() else len(ranks)
        if totals := _totals_line(block, figures, kept=block.count, nouns=nouns, shown=shown):
            lines.append(f"  {totals}")
    return lines


def render_rank_digest(
    *,
    rank_by: Sequence[str],
    result: RankFacts,
    partition_by: Sequence[str] = (),
    ascending: bool = False,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `RankFacts` the analysis runner's reply states) into the
    digest text a successful `rank` tool call returns.

    The heading names how many ranks the limit kept of how many were ranked, in the
    nouns of the ranked column. Each line is `n. Label: figure`, with its share of the
    ranked total when the block states one that reads as a share of the whole, and a
    totals line closes the block (`_totals_line`). Each entity's `value` is the measured
    value, not the rank position the output frame's own column carries with no `limit`;
    `derived_note` states that distinction when `derived["ordinal"]` is set.

    Raises:
        ValueError: `result`'s blocks do not fit a call ranked within `partition_by`.
    """
    blocks = ranks_by_block(result)
    check_rank_blocks(blocks, partition_by=partition_by)
    nouns = _nouns(rank_by)
    unit = unit_of(result.resolved_unit, derived)
    private = frozenset(result.private_parties)
    if result.per_period:
        sections = _per_period(
            result,
            blocks,
            nouns=nouns,
            unit=unit,
            private=private,
            partition_by=partition_by,
            ascending=ascending,
        )
    elif partition_by:
        block, ranks = blocks[0]
        heading = _partitioned_heading(
            result, partition_by=partition_by, nouns=nouns, ascending=ascending
        )
        lines = _partitioned_block(
            ranks, block, partition_by=partition_by, nouns=nouns, unit=unit, private=private
        )
        if counts_only() or _partitions_past_cap(block):
            # No partition prints: the count follows the heading on its line.
            sections = [f"{heading.removesuffix(':')}. {lines[0]}", *lines[1:]]
        else:
            sections = [heading, *lines]
    else:
        block, ranks = blocks[0]
        sections = _single_block(
            result, block, ranks, nouns=nouns, unit=unit, private=private, ascending=ascending
        )
    if pooled := _pooled_sentence(result.pooled_parties):
        sections.append(pooled)
    if result.overall_coverage_fraction < 1:
        sections.append(
            f"The ranked values cover "
            f"{printed_share(result.overall_coverage_fraction, 1.0, unit=_FRACTION).text} "
            "of the data."
        )
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    return finish_sections(
        sections, exclusions=exclusions, time=time, derived=derived, units=(unit,)
    )


def joined_columns(columns: Sequence[str]) -> str:
    """The partition columns in their nouns: `recipient`, or `recipient and sector`."""
    return " and ".join(column_nouns(column)[0] for column in columns)
