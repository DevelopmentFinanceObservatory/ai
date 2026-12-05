"""The digest of a `rank` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_analysis_engine.artifact import Exclusion, Interval, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity
from dfo_analysis_engine.place_type import party_roles_on
from dfo_analysis_engine.time_grain import span_label
from dfo_client_contract.analysis_summary import LIST_CAP

from analysis_mcp.digest.shared import (
    _ORIGIN_ROLES,
    _OTHER_MEMBER_NOUNS,
    _absent_clause,
    _artifact_sections,
    _derived_note,
    _format_number,
    _identity_block,
    _key_text,
    _rows,
    _truncation_note,
    _unit_text,
    result_warnings_block,
)
from analysis_mcp.summary.models import (
    BlockRanks,
    Bounded,
    EntityRank,
    KeyPairs,
    PooledParties,
    RankBlock,
    RankFacts,
    check_rank_blocks,
    ranks_by_block,
)

# What a rank's pooled party count calls the parties of a role: the origin roles' members,
# the destination role's recipients, and `parties` for any other role.
_POOLED_NOUNS: dict[str, str] = {
    **dict.fromkeys(_ORIGIN_ROLES, "providers"),
    **dict.fromkeys(party_roles_on("destination"), "recipients"),
}


def _pooled_clause(pooled: Bounded[PooledParties]) -> str:
    """`, pooling up to 3 recipients`: the most parties of each role a rank's kept value
    pools, each count a maximum; empty when no entry is shown."""
    parts = [
        f"up to {entry.count} {_POOLED_NOUNS.get(entry.role, _OTHER_MEMBER_NOUNS[1])}"
        for entry in pooled.shown
    ]
    return f", pooling {' and '.join(parts)}" if parts else ""


_RANK_ORDER_SELECTION = f"kept the first {LIST_CAP} in rank order, rank 1 first"


def _rank_time_line(
    time: Time | None, *, per_period: bool, periods_in_window: Bounded[str]
) -> str | None:
    """`time: rows are labelled {label}; real periods span {start} to
    {end}...` for an `Interval`, where `{label}` is the one `time_period`
    every collapsed row carries (`span_label(periods_in_window)`, as
    the analysis runner's `rank` stamps it). `None` for a plain `Observation` or an
    absent `time`.

    `per_period=True` states which periods were ranked instead, since each
    row carries the period it was ranked in: each of them, or, when the list is
    cut, how many and the first and the latest. `None` when `periods_in_window`
    is empty, which a real call never has but a hand-built `RankFacts` in a
    test may.
    """
    shown = periods_in_window.shown
    if not shown:
        return None
    if per_period:
        ranked = (
            ", ".join(shown)
            if periods_in_window.complete
            else f"{periods_in_window.count:,}, {shown[0]} to {shown[-1]}"
        )
        return (
            f"time: each row's time_period is the period it was ranked in; periods ranked: {ranked}"
        )
    if not isinstance(time, Interval):
        return None
    # The first and the latest period bound the label however the list is cut.
    text = (
        f"time: rows are labelled {span_label(shown)}; real periods span {time.start} to {time.end}"
    )
    return text + _absent_clause(time)


def _rank_line(
    rank: EntityRank,
    *,
    private: frozenset[tuple[str, str]],
    within: frozenset[str] = frozenset(),
) -> str:
    """One entity's rank, value, rows and coverage, its key less the `within`
    columns its partition's heading names."""
    own = tuple(pair for pair in rank.entity_key if pair[0] not in within)
    return (
        f"  #{rank.rank} {_key_text(own, private=private)}: {_format_number(rank.value)} "
        f"[{_rows(rank.row_count)}, coverage={rank.coverage_fraction:.0%}]"
    )


def _partitioned_rank_block(
    ranks: Sequence[EntityRank],
    block: RankBlock,
    *,
    partition_by: Sequence[str],
    private: frozenset[tuple[str, str]],
) -> str:
    """`block`, ranked within the partitions `partition_by` names, as one block per
    partition it shows under its key, holding its shown `ranks`, the `LIST_CAP`
    lines shared across partitions (`dfo_client_contract.analysis_summary.preview_counts`). A partition shown in
    part says how many it holds, and the partitions past the cap are named with
    their counts, up to `LIST_CAP` of them."""
    within = frozenset(partition_by)
    groups: dict[KeyPairs, list[EntityRank]] = {}
    for rank in ranks:
        key = tuple(pair for pair in rank.entity_key if pair[0] in within)
        groups.setdefault(key, []).append(rank)
    lines = [f"{block.count} ranked entit(y/ies) in {block.partition_count} partition(s):"]
    for partition in block.partitions:
        group = groups.get(partition.key, [])
        lines.append(
            f"  {_key_text(partition.key, private=private)} "
            f"({len(group)} of {partition.count} shown):"
        )
        lines.extend("  " + _rank_line(rank, private=private, within=within) for rank in group)
    omitted = block.omitted_partitions
    if omitted.count:
        named = "; ".join(
            f"{_key_text(partition.key, private=private)} ({partition.count} ranked)"
            for partition in omitted.shown
        )
        more_count = omitted.count - len(omitted.shown)
        more = f"; and {more_count} more" if more_count > 0 else ""
        lines.append(f"  ... {omitted.count} partitions not shown: {named}{more}.")
    if len(ranks) < block.count:
        lines.append(
            "  ... the result frame holds every entry; read it by the frame reference below."
        )
    return "\n".join(lines)


def _rank_block(
    ranks: Sequence[EntityRank],
    block: RankBlock,
    *,
    private: frozenset[tuple[str, str]],
    partition_by: Sequence[str] = (),
) -> str:
    """`block`'s shown `ranks`, already in rank order, as a `_rank_line`-per-entity
    block under its count: the collapse mode's own single block, or one
    period's own ranking when ranked per period. Ranked within partitions, the
    lines are shared across them (`_partitioned_rank_block`)."""
    if partition_by:
        return _partitioned_rank_block(ranks, block, partition_by=partition_by, private=private)
    lines = [_rank_line(rank, private=private) for rank in ranks]
    text = "\n".join([f"{block.count} ranked entit(y/ies):", *lines])
    return text + _truncation_note(ranks, block.count, selection=_RANK_ORDER_SELECTION)


def _rank_blocks(
    result: RankFacts,
    blocks: BlockRanks,
    *,
    private: frozenset[tuple[str, str]],
    partition_by: Sequence[str],
) -> str:
    """Every shown block of `result`, each beside its shown ranks
    (`summary.ranks_by_block`): one ranking, or one per period, each capped and
    truncation-noted alike, under its period's heading. Ranked per period over more
    periods than the summary shows, a last line counts the periods left out. Ranks per
    period of more than `LIST_CAP` shown lines show the latest period's alone, the
    others by their headings (`_latest_rank_block`)."""
    if not result.per_period:
        block, ranks = blocks[0]
        return _rank_block(ranks, block, private=private, partition_by=partition_by)
    if not blocks:
        # A limit that keeps no rank leaves no period to head: the count line a
        # ranking overall of no ranks renders.
        return "0 ranked entit(y/ies):"
    shown_blocks = result.rank_blocks
    if len(result.entity_ranks.shown) > LIST_CAP:
        return _latest_rank_block(
            blocks, shown_blocks.count, private=private, partition_by=partition_by
        )
    texts = []
    for block, ranks in blocks:
        text = _rank_block(ranks, block, private=private, partition_by=partition_by)
        texts.append(f"{block.time_period}:\n  " + text.replace("\n", "\n  "))
    if not shown_blocks.complete:
        texts.append(
            f"... {shown_blocks.count - len(shown_blocks.shown):,} more periods not shown "
            f"(kept the first and the latest {shown_blocks.cap - 1}); the frame holds every "
            "period's ranks"
        )
    return "\n".join(texts)


def _rank_block_heading(block: RankBlock) -> str:
    """A per-period block's headings with no rank lines under them: its period, and
    its count line as a block shown in full opens with it."""
    partitions = f" in {block.partition_count} partition(s)" if block.partitions else ""
    return f"{block.time_period}:\n  {block.count} ranked entit(y/ies){partitions}:"


def _latest_rank_block(
    blocks: BlockRanks,
    period_count: int,
    *,
    private: frozenset[tuple[str, str]],
    partition_by: Sequence[str],
) -> str:
    """Ranks per period showing more than the `LIST_CAP` lines a digest shows: a heading
    with its counts for each earlier period, the first and the latest up to `LIST_CAP`
    periods in all, then the latest period's block in full, and the count of the
    periods left out of both."""
    *earlier, (latest, latest_ranks) = blocks
    if len(earlier) > LIST_CAP - 1:
        earlier = [earlier[0], *earlier[len(earlier) - (LIST_CAP - 2) :]]
    lines = [_rank_block_heading(block) for block, _ in earlier]
    text = _rank_block(latest_ranks, latest, private=private, partition_by=partition_by)
    lines.append(f"{latest.time_period}:\n  " + text.replace("\n", "\n  "))
    lines.append("... ranks shown for the latest period only; the frame holds every period's ranks")
    left_out = period_count - len(earlier) - 1
    if left_out:
        lines.append(
            f"... {left_out:,} more periods not shown (kept the first and the latest "
            f"{len(earlier)}); the frame holds every period's ranks"
        )
    return "\n".join(lines)


def render_rank_digest(
    *,
    rank_by: Sequence[str],
    result: RankFacts,
    partition_by: Sequence[str] = (),
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `RankFacts` the analysis runner's reply
    states) into the digest text a successful `rank` tool call returns.

    `result.per_period=True` renders one block per period instead of one
    ranking overall -- each entity's own `value` here is still the measured
    value (`EntityRank.value`), not the rank position the output *frame*'s
    own column carries with no `limit`; `_derived_note` states that
    distinction when `derived["ordinal"]` is set.

    `result.limit` adds the kept and ranked counts to the header, and the rank
    block lists the entries the output frame holds. A caller who wants the
    entries past the limit drops `limit`. `partition_by` names the columns the
    ranking was split by in the header, and the limit is then per partition.

    Raises:
        ValueError: `result`'s blocks do not fit a call ranked within `partition_by`.
    """
    blocks = ranks_by_block(result)
    check_rank_blocks(blocks, partition_by=partition_by)
    reduction_text = result.aggregation if result.aggregation is not None else "(raw value)"
    if result.window_start is None:
        window_text = "(no window)"
    elif result.window_start == result.window_end:
        window_text = result.window_start
    else:
        window_text = f"{result.window_start}..{result.window_end}"
    within = f" within each {', '.join(partition_by)}" if partition_by else ""
    header = f"rank: {', '.join(rank_by)}{within} by {reduction_text}, window {window_text}"
    if result.per_period:
        header += ", per_period=True"
    if result.limit is not None:
        scopes = [" per partition"] if partition_by else []
        if result.per_period:
            scopes.append(" per period")
        scope = "".join(scopes)
        counted = "rows" if result.per_period else "entities"
        header += (
            f", limit {result.limit}{scope} (kept {result.kept_rank_count} of "
            f"{result.entity_ranks.count} ranked {counted})"
        )
    header += _pooled_clause(result.pooled_parties)

    # Each block shows the head of its ranks. The ranks within the limit come in
    # the order the caller asked for (`ascending`, or its default) within each
    # period, so the head is what a caller asking for "the 20 lowest" or "the 20
    # highest" wants. The largest magnitudes would show the far end of the
    # ranking from rank 1.
    private = frozenset(result.private_parties)
    ranks_block = _rank_blocks(result, blocks, private=private, partition_by=partition_by)

    unit_line = f"unit: {_unit_text(result.resolved_unit)}"
    coverage_line = f"overall coverage: {result.overall_coverage_fraction:.1%}"

    sections = [header, ranks_block, unit_line, coverage_line]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    time_line = _rank_time_line(
        time, per_period=result.per_period, periods_in_window=result.periods_in_window
    )
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=time_line))
    derived_note = _derived_note(derived)
    if derived_note is not None:
        sections.append(derived_note)
    sections.append(
        _identity_block(
            op_spec_hash=op_spec_hash,
            content_version=content_version,
            execution_identity=execution_identity,
        )
    )
    return "\n\n".join(sections)
