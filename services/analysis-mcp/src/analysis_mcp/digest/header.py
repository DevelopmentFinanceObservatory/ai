"""The digest of any verb summary: dispatch to the verb's renderer, the header-only fallback, and the cells a digest names."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import Any

from common.mcp.echoed_text import escape_control_chars, truncate_value
from common.mcp.warning_audience import ONE_YEAR_MEMBERS, for_model
from common.reading.breakdown_labels import NO_LABELS, Cell, CellLabels, widest_cell_text
from dfo_client_contract.analysis_summary import LIST_CAP

from analysis_mcp.digest.aggregate import render_aggregate_digest
from analysis_mcp.digest.compare import render_compare_digest, render_sum_of_digest
from analysis_mcp.digest.growth import render_growth_digest
from analysis_mcp.digest.one_year import one_year_cells, one_year_warning
from analysis_mcp.digest.paired import render_paired_digest
from analysis_mcp.digest.quotient_of import render_quotient_of_digest
from analysis_mcp.digest.rank import render_rank_digest
from analysis_mcp.digest.row_ops import render_filter_digest, render_join_digest
from analysis_mcp.digest.share_of import render_share_of_digest
from analysis_mcp.digest.shared import (
    ORIGIN_ROLES,
    cell_label,
    cell_name,
    counted,
    derived_note,
    exclusions_sentences,
    forget_caveats,
    listed,
    missing_periods_sentence,
    result_warnings_block,
    stating_move_facts,
)
from analysis_mcp.summary.checks import LeftOutParameter, RecomputedInput, Rolling, VerbSummary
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
from analysis_mcp.summary.result import AnalysisWarning

logger = logging.getLogger(__name__)

# The most characters a verb digest renders before it falls back to its header
# (`_render_summary_digest`), counted before the preface sentences and the `Next:` line
# a caller adds. Rendered with every cell labelled at `MAX_LABEL_CHARS` (200), the
# largest digest of every spec-kit `analysis-summary` vector is 8,995 characters (a
# partitioned per-period `rank`), and of analysis-mcp's recorded bounded summaries
# 4,955 (a `filter` of 20 rows). The ceiling is a backstop well above both.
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


# The longest warning message `_answer_warnings_section` shows, once escaped. dfo-apis
# writes each message to be read alone, so the cap sits above the catalogue's longest.
# This service's own `one_year_members` shows whole: it words at most
# `common.reading.one_year.MAX_STATED` changes, each naming a few members, and counts the rest.
_WARNING_MESSAGE_CHARS = 600


def _answer_warnings_section(warnings: Sequence[AnalysisWarning]) -> str:
    """The section naming each warning dfo-apis raised for the whole answer, by its
    message, the first `LIST_CAP` in the order stated."""
    lines = ["Read before using these figures:"]
    for warning in warnings[:LIST_CAP]:
        message = escape_control_chars(warning.message)
        if len(message) > _WARNING_MESSAGE_CHARS and warning.code != ONE_YEAR_MEMBERS:
            message = message[:_WARNING_MESSAGE_CHARS] + _TRUNCATED
        lines.append(f"  - {message}")
    if len(warnings) > LIST_CAP:
        more = counted(len(warnings) - LIST_CAP, ("warning", "warnings"))
        lines.append(f"  ... and {more} more.")
    return "\n".join(lines)


def stating_one_year(summary: VerbSummary, *, labels: CellLabels) -> VerbSummary:
    """`summary` with its `one_year_members` worded as the first of its
    `answer_warnings` (`one_year_warning`), each member and entity by its label in
    `labels`, so its result and its digest state one text."""
    token = cell_label.set(labels.label)
    try:
        answer_warnings = _stated_warnings(summary)
    finally:
        cell_label.reset(token)
    return summary.model_copy(update={"answer_warnings": answer_warnings, "one_year_members": ()})


def _stated_warnings(summary: VerbSummary) -> tuple[AnalysisWarning, ...]:
    own = one_year_warning(summary.one_year_members, role_keys=summary.role_keys)
    return summary.answer_warnings if own is None else (own, *summary.answer_warnings)


def digest_cells(summary: VerbSummary) -> tuple[str, list[Cell]]:
    """`render_summary_digest` of `summary` with no labels, and the `(column, value)`
    cells it names, in the order it names them: the cells whose labels the digest can
    show (`common.reading.breakdown_labels.label_cells`), and no cell the list caps leave out.
    Those of the one-year statement (`one_year_cells`) come first, so a cut in how many
    labels are read never leaves the statement unnamed.
    A caller that reads no label for any of them shows this digest as it is."""
    named: list[Cell] = []

    def record(column: str, value: str) -> None:
        named.append((column, value))

    token = cell_label.set(record)
    named_token = _named_cells.set(named)
    try:
        digest = _render_summary_digest(summary)
        return digest, [*one_year_cells(summary.one_year_members), *named]
    finally:
        _named_cells.reset(named_token)
        cell_label.reset(token)


def render_summary_digest(
    summary: VerbSummary,
    *,
    labels: CellLabels = NO_LABELS,
    decided: bool = False,
) -> str:
    """The digest of a verb call the runner `summary` states, rendered by its
    verb's `render_*_digest` from the summary's facts, canonical parameters,
    derived marker, exclusions and time, ending with the latest year its
    relative periods were filled from (`_rolling_section`). Each warning the answer
    raised for the whole answer follows the digest's heading block
    (`_answer_warnings_section`), whichever result the verb gives.
    Every key's cell reads as its label in `labels`, else as its
    value. `decided` says `digest_cells` already settled that the verb digest fits
    with every named cell at its widest labelled text, so only the final length is
    checked against `DIGEST_MAX_CHARS`."""
    token = cell_label.set(labels.label)
    try:
        if decided:
            return _render_summary_digest(summary, decided=True)
        return _render_summary_digest(summary)
    finally:
        cell_label.reset(token)


# The sentence a digest states in place of a result too large to show.
DETAIL_OMITTED_LINE = "Too large to show here, so chart draws it and export_data downloads it"


def render_header_digest(summary: VerbSummary) -> str:
    """The digest of a summary that states its header alone, its result past the byte
    ceiling (`VerbSummary.detail_omitted`) or its digest past `DIGEST_MAX_CHARS`: `{Verb}
    result of {rows} rows.` and that it is too large to show, then the warnings (the
    result's where the summary holds one, the first `LIST_CAP` beside the count of all of
    them), what it leaves out (by rows per reason where a minimal header states only
    those counts), missing periods and the derived note."""
    verb = summary.verb.removesuffix("_of").replace("_", " ")
    sections = [
        f"{verb[0].upper()}{verb[1:]} result of {counted(summary.rows, ('row', 'rows'))}. "
        f"{DETAIL_OMITTED_LINE}."
    ]
    all_warnings = (
        summary.warnings if summary.result is None else getattr(summary.result, "warnings", ())
    )
    if all_warnings:
        shown = all_warnings[:LIST_CAP]
        total = len(all_warnings) if summary.warning_count is None else summary.warning_count
        block = result_warnings_block(shown)
        if total > len(shown):
            block += f"\n  ... {counted(total, ('warning', 'warnings'))} in all"
        sections.append(block)
    sections.extend(exclusions_sentences(summary.exclusions, summary.exclusion_counts))
    if (missing := missing_periods_sentence(summary.time)) is not None:
        sections.append(missing)
    if (note := derived_note(summary.derived)) is not None:
        sections.append(note)
    return "\n".join(sections)


def _render_summary_digest(summary: VerbSummary, *, decided: bool = False) -> str:
    """`summary`'s verb digest, or past `DIGEST_MAX_CHARS` its header digest
    (`render_header_digest`), which keeps the counts, logged as one warning. While
    `digest_cells` collects the cells
    (`_named_cells`), the size counted is the digest with each named cell at the most
    `_cell` writes under any label (`widest_cell_text`), so the call's one decision holds
    for the labelled render (`decided`). The labelled render is checked again, and a
    digest past the ceiling still renders as its header. The cells the verb digest
    named are forgotten on a fallback, since the header digest shows none of them."""
    digest = _render_verb_digest(summary)
    named = None if decided else _named_cells.get()
    worst = len(digest) + sum(
        widest_cell_text(value) - len(truncate_value(value)) for _, value in named or ()
    )
    if worst <= DIGEST_MAX_CHARS:
        return digest
    logger.warning(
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
    forget_caveats()
    return _with_added(summary, render_header_digest(summary))


def _render_verb_digest(summary: VerbSummary) -> str:
    parameters = summary.parameters
    result = summary.result
    render: Callable[..., str]
    own: dict[str, Any] = {}
    if result is None:
        return _with_added(summary, render_header_digest(summary))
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
                "ascending": parameters.get("ascending") is True,
            }
        case FilterFacts():
            render = render_filter_digest
            own = {"predicates": list(parameters.get("predicates", ()))}
        case CompareFacts():
            render = render_compare_digest
        case PairedFacts():
            render = render_paired_digest
            own = {"verb": summary.verb, "on": parameters["on"]}
        case SumOfFacts():
            render = render_sum_of_digest
        case ShareOfFacts():
            render = render_share_of_digest
            own = {
                "numerator_entity": parameters.get("numerator_entity") or {},
                "numerator_by": parameters.get("numerator_by") or (),
            }
        case QuotientOfFacts():
            render = render_quotient_of_digest
        case JoinFacts():
            render = render_join_digest
        case _:
            raise TypeError(f"no digest renders a {type(result).__name__}")
    with stating_move_facts(summary.move_facts):
        digest = render(
            result=result,
            **own,
            derived=summary.derived,
            exclusions=summary.exclusions or (),
            time=summary.time,
        )
    return _with_added(summary, digest)


def _left_out_sentence(summary: VerbSummary) -> str | None:
    """The members a sum left out on request (`AggregateOpSpec.leave_out`), and what that
    leaves in, `None` for a call that left none out."""
    entries = [LeftOutParameter(**one) for one in summary.parameters.get("leave_out", ())]
    if not entries:
        return None
    named = [cell_name(entry.column, value) for entry in entries for value in entry.values]
    said = f"The sum leaves out {listed(named)}."
    if any(coverage.group for entry in entries for coverage in entry.covered.values()):
        said += " A group goes by its current members in every period."
    if any(entry.column in {"origin", *ORIGIN_ROLES} for entry in entries):
        said += " Core contributions to multilaterals stay in the multilaterals' figures."
    return said


def _with_added(summary: VerbSummary, digest: str) -> str:
    """`digest` with the members the call left out (`_left_out_sentence`) and each
    warning the answer raised for the whole answer after its heading block
    (`_answer_warnings_section`), and the latest year the call's
    relative periods were filled from at its end. The heading block is the first line
    and each line after it that is indented or follows a line ending in a colon, so a
    sub-heading (a ranking's period or partitions) stays with its list. The statement of
    a change's one-year members comes first (`one_year_warning`). Only the warnings a
    model reads show (`common.mcp.warning_audience`). The StatVars each summed read added up stay in
    `structuredContent` (`VerbResult.stat_vars_summed`)."""
    headed = [] if (left_out := _left_out_sentence(summary)) is None else [left_out]
    if shown := for_model(_stated_warnings(summary)):
        headed.append(_answer_warnings_section(shown))
    if headed:
        lines = digest.split("\n")
        end = 1
        while end < len(lines) and (lines[end].startswith(" ") or lines[end - 1].endswith(":")):
            end += 1
        digest = "\n".join([*lines[:end], *headed, *lines[end:]])
    added = [] if summary.rolling is None else [_rolling_section(summary.rolling)]
    return "\n".join([digest, *added])
