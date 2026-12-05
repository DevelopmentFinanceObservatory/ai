"""The digest of a `share_of` result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dfo_analysis_engine.artifact import Exclusion, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity
from dfo_analysis_engine.unit_refs import PERCENT_UNIT
from dfo_client_contract.analysis_summary import LIST_CAP

from analysis_mcp.digest.shared import (
    _MAGNITUDE_SELECTION,
    _NO_DENOMINATOR_MATCH,
    _NO_SHARED_PERIOD,
    _artifact_sections,
    _coverage_line,
    _derived_note,
    _dropped_keys_lines,
    _dropped_line_covers,
    _format_number,
    _identity_block,
    _key_text,
    _periods_left_out_lines,
    _shown_warnings,
    _side_text,
    _sources_clause,
    _time_line,
    _truncation_note,
    _two_sided_pooled_lines,
    _unit_text,
    result_warnings_block,
)
from analysis_mcp.summary.models import PeriodShare, ShareOfFacts


def _percent_text(share: PeriodShare) -> str:
    """`share`'s value as its output row holds it, already in per cent."""
    return f"{share.percent:.3f}%"


def _share_line(share: PeriodShare) -> str:
    return (
        f"  {share.time_period}: {_format_number(share.numerator_value)} / "
        f"{_format_number(share.denominator_value)} = {_percent_text(share)}"
    )


def _first_latest_text(first: PeriodShare, latest: PeriodShare, *, count: int) -> str:
    """The earliest and the latest of `count` chronological shares, or the one
    share when there is one."""
    if count == 1:
        return f"only {first.time_period}: {_percent_text(first)}"
    return (
        f"first {first.time_period}: {_percent_text(first)}; "
        f"latest {latest.time_period}: {_percent_text(latest)}"
    )


def _key_share_block(
    key: tuple[tuple[str, str], ...], shares: Sequence[PeriodShare], *, count: int
) -> str:
    """One key's shares under a heading stating its first and latest share. A key with
    more than the `count` shares shown states how many it has, and its largest share,
    which the summary keeps beside its first and its latest and which can fall in a
    period no other shown share is near."""
    key_text = _key_text(key)
    lines = [_share_line(share) for share in shares]
    if count == len(shares):
        first_latest = _first_latest_text(shares[0], shares[-1], count=len(shares))
        return "\n".join([f"{key_text} [{len(shares)} period(s)], {first_latest}:", *lines])
    # `max` keeps the earliest of equal shares, as the summary's rule picks it.
    largest = max(shares, key=lambda share: abs(share.percent))
    heading = (
        f"{key_text} [{count:,} period(s), {len(shares)} shown], "
        f"first {shares[0].time_period}: {_percent_text(shares[0])}; "
        f"largest {largest.time_period}: {_percent_text(largest)}; "
        f"latest {shares[-1].time_period}: {_percent_text(shares[-1])}:"
    )
    note = (
        f"  ... {count - len(shares):,} more periods not shown (kept the first, the largest "
        "and the latest); the frame holds every period's shares"
    )
    return "\n".join([heading, *lines, note])


def _key_share_heading(
    key: tuple[tuple[str, str], ...], shares: Sequence[PeriodShare], *, count: int
) -> str:
    """One key's heading with no period lines: its share count and its first, largest
    and latest share, or its one share. The summary keeps a key's largest share among
    those it shows, so `max` over them is the key's largest."""
    key_text = _key_text(key)
    if count == 1:
        return f"{key_text} [1 period(s)], {_first_latest_text(shares[0], shares[0], count=1)}"
    # `max` keeps the earliest of equal shares, as the summary's rule picks it.
    largest = max(shares, key=lambda share: abs(share.percent))
    return (
        f"{key_text} [{count:,} period(s)], "
        f"first {shares[0].time_period}: {_percent_text(shares[0])}; "
        f"largest {largest.time_period}: {_percent_text(largest)}; "
        f"latest {shares[-1].time_period}: {_percent_text(shares[-1])}"
    )


def render_share_of_digest(
    *,
    result: ShareOfFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `ShareOfFacts` the analysis runner's reply
    states) into the digest text a successful `share_of` tool call returns.

    Every share prints as its output row holds it, in per cent, which the
    header names. An un-keyed call states its first and latest share on the
    line after the header, ahead of everything a reader keeping only the
    digest's start could lose, then renders one flat, magnitude-capped list
    of period shares. A keyed call (`numerator_by` non-empty) instead
    renders one block per key, its heading stating that key's first and
    latest share -- `result.period_shares` is already grouped by key, then
    by period, in the order `run_share_of` built it (sorted keys, sorted
    periods within each), so grouping here needs no re-sort. The keys shown
    are those whose own largest-magnitude share is largest, the same
    selection rule every other renderer's own grouped list uses. A keyed
    call of more than `LIST_CAP` (key, period) pairs prints each key's
    heading alone, with its share count and its first, largest and latest
    share, and no period lines.
    """
    unit_text = _unit_text(PERCENT_UNIT)
    shares = result.period_shares
    keyed = any(share.key for share in shares.shown)
    lead: list[str] = []
    if keyed:
        grouped: dict[tuple[tuple[str, str], ...], list[PeriodShare]] = {}
        for share in shares.shown:
            grouped.setdefault(share.key, []).append(share)
        counts = {entry.key: entry.count for entry in result.key_share_counts}
        head = f"share_of: {result.key_count} key(s), {shares.count} matched (key, period) pair(s)"
        if shares.count <= LIST_CAP:
            shares_block = "\n\n".join(
                _key_share_block(key, held, count=counts[key]) for key, held in grouped.items()
            )
        else:
            shares_block = "\n".join(
                [
                    *(
                        _key_share_heading(key, held, count=counts[key])
                        for key, held in grouped.items()
                    ),
                    f"  ... no period lines: the {shares.count:,} (key, period) pairs are more "
                    f"than the {LIST_CAP} lines a digest shows; the frame holds every period's "
                    "shares",
                ]
            )
        shares_block += _truncation_note(
            list(grouped), result.key_count, selection=_MAGNITUDE_SELECTION
        )
    else:
        head = f"share_of: {shares.count} matched period(s)"
        if result.first_share is not None and result.latest_share is not None:
            lead.append(
                _first_latest_text(result.first_share, result.latest_share, count=shares.count)
            )
        # The facts hold the largest shares, in chronological order. The periods of
        # smallest share are left out, and they are often the direct answer to "in
        # which periods was this share near zero?"
        lines = [_share_line(share) for share in shares.shown]
        shares_block = "\n".join([f"{shares.count} period share(s):", *lines])
        shares_block += _truncation_note(shares.shown, shares.count, selection=_MAGNITUDE_SELECTION)

    clause = _sources_clause(result, head=head)
    header = f"{head}{clause}, in per cent ({unit_text})"
    label_line = (
        f"stat_var {result.stat_var}: "
        f"{_side_text(result.numerator_stat_var, result.numerator_resolved_unit)} as a share of "
        f"{_side_text(result.denominator_stat_var, result.denominator_resolved_unit)}"
    )
    coverage_line = _coverage_line(result, keyed=keyed)

    # What the share leaves out comes straight after the header, the first
    # and latest share and the label, as `render_quotient_of_digest` places
    # it, so a reader keeping only the digest's start still has it.
    sections = [
        header,
        *lead,
        label_line,
        *_two_sided_pooled_lines(
            result,
            keyed_roles=frozenset(role for share in shares.shown for role, _ in share.key),
        ),
        *_periods_left_out_lines(result),
        *_dropped_keys_lines(
            (
                (_NO_DENOMINATOR_MATCH, result.unmatched_keys),
                (_NO_SHARED_PERIOD, result.keys_without_shared_period),
            )
        ),
        shares_block,
        coverage_line,
    ]
    if warnings := _shown_warnings(result, clause=clause):
        sections.append(result_warnings_block(warnings))
    sections.extend(
        _artifact_sections(
            exclusions=[
                exclusion for exclusion in exclusions if not _dropped_line_covers(exclusion)
            ],
            time_line=_time_line(time),
        )
    )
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
