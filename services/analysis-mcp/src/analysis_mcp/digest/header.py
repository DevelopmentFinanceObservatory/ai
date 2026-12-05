"""The digest of any verb summary: dispatch to the verb's renderer, the header-only fallback, and the cells a digest names."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import Any

from common.mcp.echoed_text import escape_control_chars, truncate_value
from common.reading.breakdown_labels import NO_LABELS, Cell, CellLabels, widest_cell_text
from dfo_client_contract.analysis_summary import LIST_CAP

from analysis_mcp.digest.aggregate import render_aggregate_digest
from analysis_mcp.digest.compare import render_compare_digest, render_sum_of_digest
from analysis_mcp.digest.growth import render_growth_digest
from analysis_mcp.digest.paired import render_paired_digest
from analysis_mcp.digest.quotient_of import render_quotient_of_digest
from analysis_mcp.digest.rank import render_rank_digest
from analysis_mcp.digest.row_ops import render_filter_digest, render_join_digest
from analysis_mcp.digest.share_of import render_share_of_digest
from analysis_mcp.digest.shared import (
    _artifact_sections,
    _cell_label,
    _derived_note,
    _identity_block,
    _time_line,
    result_warnings_block,
)
from analysis_mcp.summary.checks import RecomputedInput, Rolling, VerbSummary
from analysis_mcp.summary.models import (
    AggregateFacts,
    CompareFacts,
    FilterFacts,
    GrowthFacts,
    JoinFacts,
    PairedFacts,
    QuotientOfFacts,
    RankFacts,
    ShareOfFacts,
    SumOfFacts,
)
from analysis_mcp.summary.result import AnalysisWarning, StatVarsSummed

logger = logging.getLogger(__name__)

# The most characters a verb digest renders before it falls back to its header
# (`_render_summary_digest`), counted before the preface sentences and the `Next:` line
# a caller adds. Rendered with every cell labelled at `MAX_LABEL_CHARS` (200),
# the largest digest of every spec-kit `analysis-summary` vector, every recorded bounded
# summary and every recorded runner reply in analysis-mcp's and the harness's
# `runner_replies.json`, in its normal, omitted and minimal forms, is 48,196 characters:
# a recorded `filter` reply of 20 rows whose many key cells each carry a label. Rounded
# up, 50,000. The two-level lists stay far below it: the largest keyed `share_of` is
# 11,819 and the largest per-period `rank` 11,994 characters.
DIGEST_MAX_CHARS = 50_000

# The cells `digest_cells` has seen the digest name while it renders, emptied when the
# digest falls back to its header (`_render_summary_digest`).
_named_cells: ContextVar[list[Cell] | None] = ContextVar("named_cells", default=None)

_TRUNCATED = "...(truncated)"


def _relative_name(offset: int) -> str:
    return "latest" if offset == 0 else f"latest{offset}"


def _recomputed_name(recomputed: RecomputedInput) -> str:
    pair = f"{recomputed.spec_id}, {recomputed.content_version}"
    named = pair if recomputed.verb is None else f"{recomputed.verb} {pair}"
    return f"{named} (alone, latest {recomputed.latest})"


def _rolling_section(rolling: Rolling) -> str:
    """The latest year a call's relative periods were filled from, each period's
    literal, each derived input computed again under that year, and each whose own
    year could not be read."""
    periods = ", ".join(
        f"{_relative_name(period.offset)} is {period.period}" for period in rolling.periods
    )
    text = (
        f"Rolling: the latest year is {rolling.latest}, the newest year at least half of "
        f"the series counted hold; {periods}."
    )
    if rolling.recomputed:
        inputs = "; ".join(_recomputed_name(recomputed) for recomputed in rolling.recomputed)
        text += (
            f" This call computed its rolling inputs again under the latest year "
            f"{rolling.latest}, so their values here can differ from their own results: "
            f"{inputs}."
        )
    if rolling.unconfirmed:
        inputs = "; ".join(
            f"{frame.spec_id}, {frame.content_version}" for frame in rolling.unconfirmed
        )
        text += (
            f" The latest year of each of these inputs could not be confirmed, so its values "
            f"here can differ from its own result: {inputs}."
        )
    return text


def _summed_line(summed: Sequence[StatVarsSummed]) -> str:
    """The line naming each dataset version the call read summed over its StatVars."""
    reads = "; ".join(
        f"{read.spec_id}, {read.content_version} added up over {read.count:,} StatVars"
        for read in summed
    )
    return f"summed: {reads}."


# The longest warning message `_answer_warnings_section` shows, once escaped. dfo-apis
# writes each message to be read alone, so the cap sits above the catalogue's longest.
_WARNING_MESSAGE_CHARS = 600


def _answer_warnings_section(warnings: Sequence[AnalysisWarning]) -> str:
    """The section naming each warning dfo-apis raised for the whole answer, its message
    first and its code after it, the first `LIST_CAP` in the order stated."""
    lines = ["Read before using these figures:"]
    for warning in warnings[:LIST_CAP]:
        message = escape_control_chars(warning.message)
        if len(message) > _WARNING_MESSAGE_CHARS:
            message = message[:_WARNING_MESSAGE_CHARS] + _TRUNCATED
        lines.append(f"  - {message} (warning {truncate_value(warning.code)})")
    if len(warnings) > LIST_CAP:
        lines.append(f"  ... and {len(warnings) - LIST_CAP} more warning(s) in warnings.")
    return "\n".join(lines)


def digest_cells(summary: VerbSummary, *, heading: str | None = None) -> tuple[str, list[Cell]]:
    """`render_summary_digest` of `summary` with no labels, and the `(column, value)`
    cells it names, in the order it names them: the cells whose labels the digest can
    show (`common.reading.breakdown_labels.label_cells`), and no cell the list caps leave out.
    A caller that reads no label for any of them shows this digest as it is."""
    named: list[Cell] = []

    def record(column: str, value: str) -> None:
        named.append((column, value))

    token = _cell_label.set(record)
    named_token = _named_cells.set(named)
    try:
        return _render_summary_digest(summary, heading=heading), named
    finally:
        _named_cells.reset(named_token)
        _cell_label.reset(token)


def render_summary_digest(
    summary: VerbSummary,
    *,
    heading: str | None = None,
    labels: CellLabels = NO_LABELS,
    decided: bool = False,
) -> str:
    """The digest of a verb call the runner `summary` states, rendered by its
    verb's `render_*_digest` from the summary's facts, canonical parameters,
    identity, derived marker, exclusions and time, with the latest year its
    relative periods were filled from (`_rolling_section`) and the StatVars each
    summed read added up (`_summed_line`) before the identity. Each warning the
    answer raised for the whole answer follows the digest's first section
    (`_answer_warnings_section`), whichever result the verb gives.
    `heading`, when given, opens a `sum_of` or `quotient_of` digest in the verb's
    place. Every key's cell reads as its label in `labels`, else as its
    value. `decided` says `digest_cells` already settled that the verb digest fits
    with every named cell at its widest labelled text, so only the final length is
    checked against `DIGEST_MAX_CHARS`."""
    token = _cell_label.set(labels.label)
    try:
        if decided:
            return _render_summary_digest(summary, heading=heading, decided=True)
        return _render_summary_digest(summary, heading=heading)
    finally:
        _cell_label.reset(token)


# The line a digest states in place of a result past the summary's byte ceiling.
DETAIL_OMITTED_LINE = "the result's detail is too large to state; read the frame"


def _unstated_line(summary: VerbSummary) -> str | None:
    """`not stated: ...`, naming the frame's role keys, exclusions and time where the
    summary states neither them nor their counts, as a minimal header states no time,
    and the derived marker where the summary is a minimal header, which leaves it out;
    `None` when it states all four."""
    unstated = [
        name
        for name, stated in (
            ("role keys", summary.role_keys is not None or summary.role_key_count is not None),
            ("exclusions", summary.exclusions is not None or summary.exclusion_counts is not None),
            ("time", summary.time is not None),
            ("derived marker", not summary.minimal_header),
        )
        if not stated
    ]
    return f"not stated: {', '.join(unstated)}" if unstated else None


def render_header_digest(summary: VerbSummary, *, heading: str | None = None) -> str:
    """The digest of a summary that states its header alone, its result past the byte
    ceiling (`VerbSummary.detail_omitted`) or its digest past `DIGEST_MAX_CHARS`: the
    `heading`, else the verb, with its rows and role keys, the counts every header
    states (StatVars, dropped keys, ranks before the limit), the line pointing to the
    frame, the warnings (the result's where the summary holds one), exclusions and
    time it states, and the identity. The first `LIST_CAP` warnings are listed with the count of all of them
    where there are more. A minimal header names its role keys by count, and its
    exclusions by rows per reason and side; what it states neither whole nor by count
    is named as not stated (`_unstated_line`)."""
    if summary.role_keys is not None:
        keys = (
            f", role keys {', '.join(summary.role_keys)}" if summary.role_keys else ", no role keys"
        )
    elif summary.role_key_count is not None:
        keys = (
            f", {summary.role_key_count} role key(s)"
            if summary.role_key_count
            else ", no role keys"
        )
    else:
        keys = ""
    counts = [f"{summary.stat_var_count} StatVar(s)"]
    if summary.dropped_key_count:
        counts.append(f"{summary.dropped_key_count} dropped key(s)")
    if summary.right_dropped_key_count:
        counts.append(f"{summary.right_dropped_key_count} right dropped key(s)")
    if summary.ranked_before_limit is not None:
        counts.append(f"{summary.ranked_before_limit} ranked before the limit")
    sections = [
        f"{heading or summary.verb}: {summary.rows} row(s){keys}, {', '.join(counts)}",
        f"{DETAIL_OMITTED_LINE}.",
    ]
    all_warnings = (
        summary.warnings if summary.result is None else getattr(summary.result, "warnings", ())
    )
    if all_warnings:
        shown = all_warnings[:LIST_CAP]
        total = len(all_warnings) if summary.warning_count is None else summary.warning_count
        block = result_warnings_block(shown)
        if total > len(shown):
            block += f"\n  ... {total} warnings in all"
        sections.append(block)
    sections.extend(
        _artifact_sections(
            exclusions=summary.exclusions,
            exclusion_counts=summary.exclusion_counts,
            time_line=_time_line(summary.time),
        )
    )
    derived_note = _derived_note(summary.derived)
    if derived_note is not None:
        sections.append(derived_note)
    unstated = _unstated_line(summary)
    if unstated is not None:
        sections.append(unstated)
    sections.append(
        _identity_block(
            op_spec_hash=summary.spec_id,
            content_version=summary.content_version,
            execution_identity=summary.execution_identity,
        )
    )
    return "\n\n".join(sections)


def _render_summary_digest(
    summary: VerbSummary, *, heading: str | None, decided: bool = False
) -> str:
    """`summary`'s verb digest, or past `DIGEST_MAX_CHARS` its header digest
    (`render_header_digest`), which keeps the counts, the line pointing to the frame
    and the identity, logged as one error. While `digest_cells` collects the cells
    (`_named_cells`), the size counted is the digest with each named cell at the most
    `_cell` writes under any label (`widest_cell_text`), so the call's one decision holds
    for the labelled render (`decided`). The labelled render is checked again, and a
    digest past the ceiling still renders as its header. The cells the verb digest
    named are forgotten on a fallback, since the header digest shows none of them."""
    digest = _render_verb_digest(summary, heading=heading)
    named = None if decided else _named_cells.get()
    worst = len(digest) + sum(
        widest_cell_text(value) - len(truncate_value(value)) for _, value in named or ()
    )
    if worst <= DIGEST_MAX_CHARS:
        return digest
    logger.error(
        "%s digest of %d characters (%d with its cells labelled) exceeds "
        "DIGEST_MAX_CHARS (%d); rendered its header",
        summary.verb,
        len(digest),
        worst,
        DIGEST_MAX_CHARS,
        extra={"spec_id": summary.spec_id, "digest_chars": len(digest)},
    )
    if named is not None:
        named.clear()
    return _with_added(summary, render_header_digest(summary, heading=heading))


def _render_verb_digest(summary: VerbSummary, *, heading: str | None) -> str:
    parameters = summary.parameters
    result = summary.result
    render: Callable[..., str]
    own: dict[str, Any] = {}
    if result is None:
        return _with_added(summary, render_header_digest(summary, heading=heading))
    match result:
        case AggregateFacts():
            render = render_aggregate_digest
            own = {
                "group_by": parameters.get("group_by", ()),
                "aggregation": parameters["aggregation"],
            }
        case GrowthFacts():
            render = render_growth_digest
            own = {
                "window_start": parameters["window_start"],
                "window_end": parameters["window_end"],
                "entity_by": parameters.get("entity_by", ()),
            }
        case RankFacts():
            render = render_rank_digest
            own = {
                "rank_by": parameters.get("rank_by", ()),
                "partition_by": parameters.get("partition_by", ()),
            }
        case FilterFacts():
            render = render_filter_digest
            own = {"predicate_count": len(parameters.get("predicates", ()))}
        case CompareFacts():
            render = render_compare_digest
        case PairedFacts():
            render = render_paired_digest
            own = {
                "verb": summary.verb,
                "on": parameters["on"],
                **({} if heading is None else {"heading": heading}),
            }
        case SumOfFacts():
            render = render_sum_of_digest
            own = {} if heading is None else {"heading": heading}
        case ShareOfFacts():
            render = render_share_of_digest
        case QuotientOfFacts():
            render = render_quotient_of_digest
            own = {} if heading is None else {"heading": heading}
        case JoinFacts():
            render = render_join_digest
        case _:
            raise TypeError(f"no digest renders a {type(result).__name__}")
    digest = render(
        result=result,
        **own,
        op_spec_hash=summary.spec_id,
        content_version=summary.content_version,
        execution_identity=summary.execution_identity,
        derived=summary.derived,
        exclusions=summary.exclusions or (),
        time=summary.time,
    )
    unstated = _unstated_line(summary)
    return _with_added(
        summary, digest if unstated is None else _before_identity(digest, [unstated])
    )


def _with_added(summary: VerbSummary, digest: str) -> str:
    """`digest` with each warning the answer raised for the whole answer after its
    first section, the heading every digest opens with (`_answer_warnings_section`),
    and the latest year the call's relative periods were filled from and the StatVars
    each summed read added up, before its identity block."""
    if summary.answer_warnings:
        heading_text, _, rest = digest.partition("\n\n")
        digest = "\n\n".join(
            [heading_text, _answer_warnings_section(summary.answer_warnings), rest]
        )
    added = [
        *([] if summary.rolling is None else [_rolling_section(summary.rolling)]),
        *([_summed_line(summary.stat_vars_summed)] if summary.stat_vars_summed else []),
    ]
    return _before_identity(digest, added) if added else digest


def _before_identity(digest: str, sections: Sequence[str]) -> str:
    """`digest` with `sections` before its identity block, the one section every
    digest ends with."""
    head, _, identity = digest.rpartition("\n\n")
    return "\n\n".join([head, *sections, identity])
