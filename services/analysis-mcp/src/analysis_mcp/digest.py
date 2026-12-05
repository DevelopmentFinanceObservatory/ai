"""Renders each verb's result into its own model-facing digest.

The harness reads `structuredContent` in code, so a model only ever sees
this digest. `executor.run` reads a verb's declared shape and row count out
of it, keeps this digest text as its step's `StepRecord.digest`, and
`harness.graph` carries that into `narrate`'s `step_summaries`. Everything
the model needs to act on has to be in this text: the result's own
`{spec_id, content_version}` pair, the computed numbers, units, coverage,
warnings, and trace identity. Each `render_*_digest` function reads only
its own verb's result facts, as dfo-apis' analysis runner states them in a
call's `summary` (`GroupSummary`, `EntityGrowth`, `PeriodComparison`,
`PeriodSum`, `PeriodQuotient`, `EntityRank` and the rest), never
`frame.rows`. The frame itself never appears in a digest.
`render_summary_digest` renders a runner summary (`summary.VerbSummary`) with
its verb's renderer.

Every list is capped at `LIST_CAP` entries, following `data_mcp.digest`'s
own discipline of bounding the model-facing text while the full result stays
reachable, here by resolving the same `{spec_id, content_version}` pair as a
downstream verb's `frame_ref`. `tests/test_digest_budget.py` catches a leak
of that bound. The facts hold only the entries the bounded summary shows,
each list a `summary.Bounded` beside the count of the whole list, and a
renderer reads those and states the counts. A rank digest shows the head of
each block of the caller-ordered ranks within the limit, since `ascending`
states which end of the ranking the caller wants. Every other renderer lists
its entries in an order the framework sets (canonical, chronological, or by
grain), which says nothing about what the caller wants, so those show the
entries of largest magnitude, as the shared rule picks them.
Each renderer's `_truncation_note` call names which rule it used. A list with
one entry per period shows its first and its latest periods, and a digest
names the periods it leaves out by their count. A list of lists (a keyed
`share_of`, a `rank` per period) shows one heading per outer entry with its
count and endpoints, and its inner lines share one allowance of `LIST_CAP`
lines. A digest still past `DIGEST_MAX_CHARS` renders as its header.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from decimal import ROUND_HALF_UP, Context, Decimal
from typing import Any, Literal

from common.mcp.echoed_text import escape_control_chars, truncate_value
from common.reading.breakdown_labels import NO_LABELS, Cell, CellLabels, cell_text, widest_cell_text
from dfo_analysis_engine.artifact import Exclusion, Interval, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity
from dfo_analysis_engine.place_type import party_roles_on
from dfo_analysis_engine.time_grain import span_label
from dfo_analysis_engine.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from dfo_frame_grammar.grammar import UnitCell

from analysis_mcp.result import AnalysisWarning, StatVarsSummed
from analysis_mcp.summary import (
    LIST_CAP,
    NAMED_CAP,
    AggregateFacts,
    BlockRanks,
    Bounded,
    CompareFacts,
    EntityGrowth,
    EntityRank,
    ExclusionCount,
    FilterFacts,
    FilterRowSummary,
    GroupSummary,
    GrowthFacts,
    JoinFacts,
    KeyPairs,
    MatchedKey,
    OneSidedPair,
    PairedCell,
    PairedFacts,
    PeriodComparison,
    PeriodQuotient,
    PeriodShare,
    PeriodSum,
    PooledParties,
    QuotientOfFacts,
    RankBlock,
    RankFacts,
    RecomputedInput,
    Rolling,
    ShareOfFacts,
    SidedFacts,
    SumOfFacts,
    VerbSummary,
    cell_count,
    check_rank_blocks,
    ranks_by_block,
    stat_var_pairing,
)
from analysis_mcp.units import unit_name

# The prefixes of the two lines in the identity block every digest ends with.
# `harness.graph` drops lines starting with either from a plan step's summary.
FRAME_REFERENCE_PREFIX = "frame reference: spec_id="
EXECUTION_IDENTITY_PREFIX = "execution_identity: "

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


def _format_number(value: float) -> str:
    """Exact, minimal, reproducible: `repr`'s own round-trip string, with a
    bare trailing `.0` dropped. `-0.0` normalises to `0.0` first --
    IEEE-754 addition of `-0.0 + 0.0` is defined to produce positive zero,
    which is a shorter, more portable normalisation than a separate
    equality check.
    """
    value = value + 0.0
    text = repr(value)
    return text[:-2] if text.endswith(".0") else text


def _signed_number_text(value: float) -> str:
    """`_format_number`, with an explicit leading `+` for a non-negative
    value -- `repr`'s own text already carries the `-` for a negative one,
    so nothing is added there. Used for an absolute growth's difference,
    where the sign is the point (an increase vs. a decrease) and a relative
    growth's per cent reading does not apply."""
    text = _format_number(value)
    return text if text.startswith("-") else f"+{text}"


def _unit_text(unit: UnitCell | None) -> str:
    """`unit` named as `units.unit_name` names it (a converted unit as
    "converted to <price basis>", a composed unit as "<numerator> per
    <denominator>"), capped the same way `truncate_value` caps
    a key value, or `'(none declared)'` when unbound. `unit` is read straight
    off input rows and carries the same unbounded-length risk as any key
    value."""
    if unit is None:
        return "(none declared)"
    return truncate_value(unit_name(unit))


# The label `_cell` names a cell by, from `render_summary_digest`'s labels while it renders.
_cell_label: ContextVar[Callable[[str, str], str | None]] = ContextVar(
    "cell_label", default=NO_LABELS.label
)

# The cells `digest_cells` has seen the digest name while it renders, emptied when the
# digest falls back to its header (`_render_summary_digest`).
_named_cells: ContextVar[list[Cell] | None] = ContextVar("named_cells", default=None)

_TRUNCATED = "...(truncated)"


# The heading of the section listing the caveats a verb's result states
# (`result_warnings_block`), which `result_warnings` reads back.
RESULT_WARNINGS_HEADING = "warnings:"
_RESULT_WARNING_BULLET = "  - "


def result_warnings_block(warnings: Sequence[str]) -> str:
    """The section of a digest listing `warnings`, the caveats a verb's result states,
    such as a facet `compare` chose on its own, each on one line, capped
    (`truncate_value`)."""
    return "\n".join(
        [
            RESULT_WARNINGS_HEADING,
            *(f"{_RESULT_WARNING_BULLET}{truncate_value(warning)}" for warning in warnings),
        ]
    )


def result_warnings(digest: str) -> tuple[str, ...]:
    """The caveats `digest` lists in its `result_warnings_block`, as that block writes
    them, or none. A run_steps step the plan does not return carries them on its line,
    since its digest is not shown."""
    for section in digest.split("\n\n"):
        heading, *lines = section.split("\n")
        if heading == RESULT_WARNINGS_HEADING:
            return tuple(
                line.removeprefix(_RESULT_WARNING_BULLET)
                for line in lines
                if line.startswith(_RESULT_WARNING_BULLET)
            )
    return ()


def _cell(column: str, value: str) -> str:
    """The text of the cell `value` of `column`: a cell's label with its value after it
    where one was read (`_cell_label`), else the value, escaped and capped
    (`common.breakdown_labels.cell_text`)."""
    return cell_text(_cell_label.get()(column, value), value)


# Follows a rank key pair whose party the frame's `{role}_party_class` column marks
# `private`, a member or a whole total alike (`dfo_analysis_engine.engine.common.private_parties`).
PRIVATE_TAG = " (party_class=private)"


def _key_text(
    key: Sequence[tuple[str, str]], *, private: frozenset[tuple[str, str]] = frozenset()
) -> str:
    """The `column=value, ...` text for an entity/group key tuple, each cell
    named by `_cell`. Each column name is left uncapped, since a column name
    is schema, not a per-row data value. A pair in `private` is followed by
    `PRIVATE_TAG`."""
    if not key:
        return "(all rows)"
    return ", ".join(
        f"{column}={_cell(column, value)}{PRIVATE_TAG if (column, value) in private else ''}"
        for column, value in key
    )


# How a flow party role's pooled parties are named in a sum's private-party line, one and
# several: its members, its private members, its whole totals and its private whole totals.
# A pool of members beside whole totals names the totals `whole total` on every role. The
# origin-axis roles share their nouns: CRS's `financingProvider` and IATI's
# `financingExtender`, the agency that extends the funds.
_ORIGIN_ROLES = party_roles_on("origin")
_MEMBER_NOUNS: dict[str, tuple[str, str]] = dict.fromkeys(_ORIGIN_ROLES, ("provider", "providers"))
_OTHER_MEMBER_NOUNS = ("party", "parties")
_PRIVATE_MEMBER_NOUNS: dict[str, tuple[str, str]] = dict.fromkeys(
    _ORIGIN_ROLES, ("private donor", "private donors")
)
_OTHER_PRIVATE_MEMBER_NOUNS = ("private party", "private parties")
_WHOLE_TOTAL_NOUNS: dict[str, tuple[str, str]] = dict.fromkeys(
    _ORIGIN_ROLES, ("whole total of providers", "whole totals of providers")
)
_WHOLE_TOTALS = ("whole total", "whole totals")
_PRIVATE_TOTAL_NOUNS: dict[str, tuple[str, str]] = dict.fromkeys(
    _ORIGIN_ROLES, ("total of private donors", "totals of private donors")
)
_OTHER_PRIVATE_TOTAL_NOUNS = ("private total", "private totals")
# What a rank's pooled party count calls the parties of a role: the origin roles' members,
# the destination role's recipients, and `parties` for any other role.
_POOLED_NOUNS: dict[str, str] = {
    **dict.fromkeys(_ORIGIN_ROLES, "providers"),
    **dict.fromkeys(party_roles_on("destination"), "recipients"),
}


def _counted(count: int, nouns: tuple[str, str], *, qualifier: str = "") -> str:
    """`3 providers`, or `3 listed providers` with `qualifier` `listed `."""
    return f"{count} {qualifier}{nouns[count != 1]}"


def _pool_text(pooled: PooledParties, *, qualifier: str = "") -> str:
    """`3 providers`, `2 whole totals of providers`, or `1 whole total and 1 provider`: the
    parties a sum pooled, members and whole totals counted apart."""
    members = pooled.count - pooled.total_count
    member_nouns = _MEMBER_NOUNS.get(pooled.role, _OTHER_MEMBER_NOUNS)
    if not pooled.total_count:
        return _counted(members, member_nouns, qualifier=qualifier)
    if not members:
        nouns = _WHOLE_TOTAL_NOUNS.get(pooled.role, _WHOLE_TOTALS)
        return _counted(pooled.count, nouns, qualifier=qualifier)
    totals = _counted(pooled.total_count, _WHOLE_TOTALS, qualifier=qualifier)
    return f"{totals} and {_counted(members, member_nouns)}"


def _private_count_text(pooled: PooledParties, count: int) -> str:
    """`24 private donors`, `1 total of private donors`, or both joined: the `count` private
    parties a sum pooled, whole totals first."""
    totals = pooled.private_total_count or 0
    parts = []
    if totals:
        parts.append(
            _counted(totals, _PRIVATE_TOTAL_NOUNS.get(pooled.role, _OTHER_PRIVATE_TOTAL_NOUNS))
        )
    if count - totals:
        parts.append(
            _counted(
                count - totals,
                _PRIVATE_MEMBER_NOUNS.get(pooled.role, _OTHER_PRIVATE_MEMBER_NOUNS),
            )
        )
    return " and ".join(parts)


def _private_clause(pooled: PooledParties, count: int) -> str:
    """`24 private donors (311400000)`: the `count` private parties a sum pooled and their
    value, over the periods when the sum spans several. A value past the finite range is left
    out, and the count stands alone."""
    if pooled.private_value is None:
        return _private_count_text(pooled, count)
    value = _format_number(pooled.private_value)
    over = f" over {pooled.periods} periods" if pooled.periods > 1 else ""
    return f"{_private_count_text(pooled, count)} ({value}{over})"


def _private_lines(pooled: Sequence[PooledParties], *, subject: str) -> list[str]:
    """One line per pooled role that held private parties: `subject` is the sum the line
    describes, and the private parties are in it because they sum like any other. A role whose
    frame carries no class column gets no line."""
    return [
        f"{subject} of {_pool_text(entry)} includes {_private_clause(entry, entry.private_count)}."
        for entry in pooled
        if entry.private_count
    ]


def _unshown_pools_lines(pooled: Bounded[PooledParties], *, subject: str) -> list[str]:
    """The line counting the pooled roles a cut `pooled` does not show, so `_private_lines`
    over its shown roles never reads as every role the sum pooled; no line when it is whole."""
    if pooled.complete:
        return []
    return [f"{subject} pools {pooled.count - len(pooled.shown)} more role(s) not shown."]


def _pooled_clause(pooled: Bounded[PooledParties]) -> str:
    """`, pooling up to 3 recipients`: the most parties of each role a rank's kept value
    pools, each count a maximum; empty when no entry is shown."""
    parts = [
        f"up to {entry.count} {_POOLED_NOUNS.get(entry.role, _OTHER_MEMBER_NOUNS[1])}"
        for entry in pooled.shown
    ]
    return f", pooling {' and '.join(parts)}" if parts else ""


def _two_sided_pooled_lines(
    result: QuotientOfFacts | ShareOfFacts, *, keyed_roles: frozenset[str] = frozenset()
) -> list[str]:
    """The private-party lines of a two-input verb's sums. A denominator that pools a role the
    numerator is keyed by ("each donor's share") divides by the sum of the listed parties, and
    says so, whether or not private parties are among them."""
    lines = [
        *_private_lines(result.numerator_pooled.shown, subject="The numerator sum"),
        *_unshown_pools_lines(result.numerator_pooled, subject="The numerator sum"),
    ]
    listed = [entry for entry in result.denominator_pooled.shown if entry.role in keyed_roles]
    for entry in listed:
        text = f"Shares of the sum of the {_pool_text(entry, qualifier='listed ')}"
        if entry.private_count:
            text += f", which includes {_private_count_text(entry, entry.private_count)}"
        lines.append(f"{text}.")
    lines.extend(
        _private_lines(
            [entry for entry in result.denominator_pooled.shown if entry not in listed],
            subject="The denominator sum",
        )
    )
    lines.extend(_unshown_pools_lines(result.denominator_pooled, subject="The denominator sum"))
    return lines


_MAGNITUDE_SELECTION = "kept the largest-magnitude entries"
_RANK_ORDER_SELECTION = f"kept the first {LIST_CAP} in rank order, rank 1 first"


def _truncation_note(shown: Sequence[object], total: int, *, selection: str) -> str:
    """A fixed-shape truncation note, at constant cost regardless of the
    true count. A larger candidate pool still changes *which* entries a
    magnitude-selecting renderer keeps, and a wider-magnitude entry costs
    more to render; `tests/test_digest_budget.py`'s truncation-cost gate
    measures that growth and holds it bounded.

    `selection` names which rule picked `shown` for this renderer; each
    call site passes its own rather than this function guessing from
    `shown` alone, since a single hardcoded string would misstate a
    positional renderer's selection (`render_rank_digest`'s).
    """
    if total <= len(shown):
        return ""
    return (
        f"\n  ... more entries not shown ({selection}); the header's own count is the true total."
    )


_EXCLUSION_REASON_TEXT: dict[str, str] = {
    "unit_unbound": "left unit unbound",
    "unit_not_selected": "declared a unit other than the one selected",
    "outside_window": "outside the requested window",
    "endpoint_missing": "had no row in window_start or window_end",
    "zero_or_sign_crossing_base": "had a zero or sign-crossing base, so a relative change is undefined",
    "non_finite": "computed to a non-finite value",
    "predicate": "removed by the predicate",
    "unmatched_key": "had no matching key on the other side",
    "beyond_limit": "ranked beyond the limit",
    "party_total": "totals of other parties, left out so no figure counts twice",
    "party_residual": "unallocated residuals, left out of a ranking of members",
}

# `entity_not_selected` and `period_unmatched` are excluded here: a
# caller's own `entity` binding asked for those rows to go, and an
# unmatched period already has its own representation on the coverage line
# (`render_compare_digest`, `render_sum_of_digest`).
_DIGEST_HIDDEN_EXCLUSION_REASONS = frozenset({"entity_not_selected", "period_unmatched"})

# Cap on how many distinct entity names an exclusion line lists before
# falling back to the bare row count.
_EXCLUSION_ENTITY_NAME_CAP = 5


def _exclusion_group_label(reason: str, side: str | None) -> str:
    """`reason (reason_text)`, or `reason, side (reason_text)` when `side`
    names one of a two-input verb's two sides."""
    reason_text = _EXCLUSION_REASON_TEXT.get(reason, reason)
    if side is None:
        return f"{reason} ({reason_text})"
    return f"{reason}, {side} ({reason_text})"


def _exclusion_entities_text(group: Sequence[Exclusion]) -> str | None:
    """`role=value, role=value, ...` for up to `_EXCLUSION_ENTITY_NAME_CAP`
    names total across every role column `group`'s exclusions declare
    entities for, sorted by role. `None` when no exclusion in `group` names
    any entity.
    """
    by_role: dict[str, list[str]] = {}
    for exclusion in group:
        for role, values in exclusion.entities.items():
            by_role.setdefault(role, []).extend(values)
    cells = [(role, value) for role in sorted(by_role) for value in by_role[role]]
    if not cells:
        return None
    return ", ".join(
        f"{role}={_cell(role, value)}" for role, value in cells[:_EXCLUSION_ENTITY_NAME_CAP]
    )


def _exclusions_block(
    exclusions: Sequence[Exclusion] | None,
    exclusion_counts: Sequence[ExclusionCount] | None = None,
) -> str | None:
    """One line per (reason, side) pair: the total row count dropped for
    that reason on that side, summed across every narrowing step that
    raised it, plus up to `_EXCLUSION_ENTITY_NAME_CAP` of the entities
    affected, keyed by role column. When `exclusions` is `None`, as a minimal
    header states them, the lines are `exclusion_counts`' rows per reason and
    side, naming no entity. `None` when there is no line to show: no exclusion,
    or every one's reason in `_DIGEST_HIDDEN_EXCLUSION_REASONS`.
    """
    if exclusions is None:
        lines = [
            f"  {_exclusion_group_label(entry.reason, entry.side)}: {entry.rows} row(s)"
            for entry in exclusion_counts or ()
            if entry.reason not in _DIGEST_HIDDEN_EXCLUSION_REASONS
        ]
        return "\n".join(["exclusions:", *lines]) if lines else None
    shown = [
        exclusion
        for exclusion in exclusions
        if exclusion.reason not in _DIGEST_HIDDEN_EXCLUSION_REASONS
    ]
    if not shown:
        return None
    by_group: dict[tuple[str, str | None], list[Exclusion]] = {}
    for exclusion in shown:
        by_group.setdefault((exclusion.reason, exclusion.side), []).append(exclusion)
    lines = []
    for (reason, side), group in by_group.items():
        total_rows = sum(exclusion.rows for exclusion in group)
        label = _exclusion_group_label(reason, side)
        line = f"  {label}: {total_rows} row(s)"
        entities_text = _exclusion_entities_text(group)
        if entities_text is not None:
            line += f" [{entities_text}]"
        lines.append(line)
    return "\n".join(["exclusions:", *lines])


def _join_and(items: Sequence[str]) -> str:
    """An English list: `a`, `a and b`, or `a, b and c`."""
    items = list(items)
    if len(items) <= 1:
        return items[0] if items else ""
    return ", ".join(items[:-1]) + " and " + items[-1]


def _absent_clause(interval: Interval) -> str:
    """`; every period in the span is present` when `interval.contiguous`,
    `; contiguity is unknown` when it's `None`, else `; {absent, and
    absent} absent` -- with a trailing `(N total)` whenever `absent` is a
    truncated sample of `absent_count`, so a capped list can never read as
    exhaustive. Every `time:` line ends with this clause."""
    if interval.contiguous is None:
        return "; contiguity is unknown"
    if interval.contiguous:
        return "; every period in the span is present"
    clause = f"; {_join_and(interval.absent)} absent"
    if interval.absent_count > len(interval.absent):
        clause += f" ({interval.absent_count} total)"
    return clause


def _time_line(time: Time | None, *, per_item_note: str = "") -> str | None:
    """`time: labels stand for the span {start} to {end}...` when `time` is
    an `Interval`, covering which periods the union spans and, via
    `_absent_clause`, which are missing. `per_item_note` points to a
    per-group window shown elsewhere on the digest, when the renderer has
    one. `None` for a plain `Observation` or an absent `time`.
    """
    if not isinstance(time, Interval):
        return None
    text = f"time: labels stand for the span {time.start} to {time.end}"
    if per_item_note:
        text += f"; {per_item_note}"
    return text + _absent_clause(time)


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


def _artifact_sections(
    *,
    exclusions: Sequence[Exclusion] | None,
    exclusion_counts: Sequence[ExclusionCount] | None = None,
    time_line: str | None,
) -> list[str]:
    """The `exclusions:`/`time:` sections every renderer appends after its
    own `warnings:` block and before `_derived_note`, in that order. The
    exclusions are `exclusion_counts` when `exclusions` is `None`
    (`_exclusions_block`). `time_line` is pre-rendered by the caller:
    `_time_line`, or `_rank_time_line` for rank."""
    sections: list[str] = []
    exclusions_block = _exclusions_block(exclusions, exclusion_counts)
    if exclusions_block is not None:
        sections.append(exclusions_block)
    if time_line is not None:
        sections.append(time_line)
    return sections


def _derived_note(derived: Mapping[str, object] | None) -> str | None:
    """A fixed-size statement naming which of this result's own inherited
    fields have become unreliable after transformation, or `None` when the
    result carries no derived marker or none of its flags makes a field
    unreliable.

    `derived` is `applied_policy.detail["derived"]` (see
    `frame_ref_resolution.DerivedMarker`), written to the trace by every
    producer verb. Every flag that's set folds into one `"; "`-joined
    sentence rather than a line per flag. `dimensionless` names no field,
    since a share states its unit (per cent) and a relative growth rate
    its own (`RELATIVE_CHANGE_UNIT`), and both are true of the result.
    """
    if not derived:
        return None
    dishonest: list[str] = []
    if derived.get("inherited_stat_var"):
        dishonest.append("stat_var (inherited; no longer names what this value measures)")
    if derived.get("ordinal"):
        dishonest.append(
            "value (a rank position, or a difference of positions -- not a measured "
            "quantity; a ratio or a relative growth rate over it is meaningless)"
        )
    if not dishonest:
        return None
    return "derived result -- do not reuse as if genuine: " + "; ".join(dishonest) + "."


def _identity_block(
    *, op_spec_hash: str, content_version: str, execution_identity: ExecutionIdentity
) -> str:
    """The identity block every verb's digest ends with, in the same shape
    and order every other renderer here uses."""
    return "\n".join(
        [
            f"{FRAME_REFERENCE_PREFIX}{op_spec_hash}, content_version={content_version} "
            "-- pass both to downstream tools.",
            f"{EXECUTION_IDENTITY_PREFIX}{execution_identity.canonical_string()}",
        ]
    )


def _time_window_text(summary: GroupSummary) -> str:
    if summary.time_period_min == summary.time_period_max:
        return summary.time_period_min
    return f"{summary.time_period_min}..{summary.time_period_max}"


def _own_window_differs(summary: GroupSummary, period_label: str | None) -> bool:
    """Whether a group's own periods cover less than the call-wide label
    every row carries. Always true when there is no call-wide label."""
    if period_label is None:
        return True
    return span_label((summary.time_period_min, summary.time_period_max)) != period_label


def _rows(count: int) -> str:
    """How many input rows a line's value sums or ranks over, as "1 row" or "3 rows"."""
    return f"{count} row" if count == 1 else f"{count} rows"


def _group_line(summary: GroupSummary, *, period_label: str | None) -> str:
    """One group's line. The group's own window shows unless it equals the
    call-wide `period_label` the header states."""
    key_text = _key_text(summary.group_key)
    window = f"{_time_window_text(summary)}, " if _own_window_differs(summary, period_label) else ""
    value_text = _format_number(summary.value)
    if summary.value_period is not None:
        value_text = f"{value_text} ({summary.value_period})"
    return f"  {key_text} [{window}{_rows(summary.row_count)}]: {value_text}"


def render_aggregate_digest(
    *,
    group_by: Sequence[str],
    aggregation: str,
    result: AggregateFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `AggregateFacts` the analysis runner's reply
    states) into the digest text a successful `aggregate` tool call returns.

    When every row carries one label (`result.period_label`, set under sum or
    mean with `time_period` outside `group_by`), the header states it once, and a
    group's line carries its own earliest and latest period only when they
    cover less than that label. Otherwise every group's line carries them.
    """
    group_by_text = (
        ", ".join(group_by) if group_by else "(none -- whole frame reduced to one group)"
    )
    header = f"aggregate: {aggregation} grouped by {group_by_text}"
    if result.period_label is not None:
        header += f"; every row's time_period is {result.period_label}"

    # The facts hold the groups of largest magnitude, in
    # the group_key's canonical sort, which the caller did not choose (see this
    # module's docstring). When `group_by` names `time_period`, the group key is
    # the time axis, so the shown years can be a scattered subset of a
    # contiguous run, and a model scanning them reads a gapped chronology as
    # contiguous.
    shown = result.group_summaries.shown
    count = result.group_summaries.count
    group_lines = [_group_line(summary, period_label=result.period_label) for summary in shown]
    groups_block = "\n".join([f"{count} group(s):", *group_lines])
    groups_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    unit_line = f"unit: {_unit_text(result.resolved_unit)}"
    coverage_line = (
        f"coverage: {result.realised_coverage_fraction:.1%} "
        f"({result.present_cell_count}/{result.expected_cell_count} expected grid cells present, "
        f"{result.skipped_cell_count} missing)"
    )

    sections = [header, groups_block, unit_line, coverage_line]
    if aggregation == "sum":
        sections.extend(_private_lines(result.pooled_parties.shown, subject="This sum"))
        sections.extend(_unshown_pools_lines(result.pooled_parties, subject="This sum"))

    if result.warnings:
        sections.append(result_warnings_block(result.warnings))

    if result.period_label is None:
        per_item_note = "each group's own window is on its line"
    elif any(_own_window_differs(summary, result.period_label) for summary in shown):
        per_item_note = "a group whose own periods cover less shows its window on its line"
    else:
        per_item_note = ""
    time_line = _time_line(time, per_item_note=per_item_note)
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


def _places_text(value: float) -> str:
    """An ordinal growth's own difference, stated in words rather than left
    as a bare signed number: 12th -> 5th is `-7`, and a negative number for
    an improvement is the single most misreadable value this toolkit
    produces. `"N places better"` for a negative change (the rank number
    went down), `"N places worse"` for a positive one, `"no change"` at
    zero. `value` is always a whole number of places (a difference of two
    integers), so `int()` never truncates a real fraction here.
    """
    places = abs(int(value))
    unit = "place" if places == 1 else "places"
    if value < 0:
        return f"{places} {unit} better"
    if value > 0:
        return f"{places} {unit} worse"
    return "no change"


def _points_places(unit: UnitCell | None, derived: Mapping[str, object] | None) -> int | None:
    """How many places a difference of two values in `unit` moves to read in percentage
    points: 2 for a fraction in `RELATIVE_CHANGE_UNIT`, or with no unit on a
    `dimensionless` input, as a runner before that unit wrote a relative growth; 0 for
    a value in `PERCENT_UNIT`; `None` for any other unit, whose difference is no
    percentage."""
    if unit == RELATIVE_CHANGE_UNIT or (
        unit is None and derived is not None and derived.get("dimensionless")
    ):
        return 2
    return 0 if unit == PERCENT_UNIT else None


# Wide enough to round any finite float's exact expansion without a signal.
_EXACT = Context(prec=400)


def _per_cent_figure(value: float, *, places: int) -> str:
    """The figure a per cent or a percentage-point difference reads as: `value` moved
    `places` places on its shortest decimal form, rounded half away from zero to one
    decimal, a trailing ".0" dropped. This is presentation-mcp's `per_cent_text` rule
    without its thousands separators, since the digest groups no number. 0.3158 moved
    two places reads `31.6`, 0.0035 moved two places `0.4`, 25 moved two places
    `2500`, and a value that rounds to zero, such as 0.00003 moved two places or float
    noise, an unsigned `0`."""
    moved = Decimal(repr(value + 0.0)).scaleb(places)
    figure = moved.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP, context=_EXACT)
    text = f"{figure:f}".removesuffix(".0")
    return "0" if text == "-0" else text


def _signed_figure(figure: str) -> str:
    """`figure` with a leading `+` unless it is negative or zero, so the sign comes
    from the rounded figure: a rise that rounds to zero reads `0`."""
    return figure if figure == "0" or figure.startswith("-") else f"+{figure}"


def _points_text(difference: float, *, places: int, signed: bool = False) -> str:
    """A difference of two per-cent-kind values in percentage points, its figure read
    by `_per_cent_figure` after moving `places` places (`_points_places`), with its
    sign where `signed` asks (`_signed_figure`). The stored number follows in
    `(value ...)` where it differs from that figure, which is where a reader finds the
    exact number: 0.4 between two relative growths reads `40 percentage points (value
    0.4)`, 12.3456 between two shares `12.3 percentage points (value 12.3456)`, -7e-15
    `0 percentage points (value -7e-15)`, and 5 `5 percentage points`."""
    points = _per_cent_figure(difference, places=places)
    stored = _format_number(difference)
    suffix = "" if stored == points else f" (value {stored})"
    figure = _signed_figure(points) if signed else points
    return f"{figure} percentage points{suffix}"


def _growth_line(
    growth: EntityGrowth, *, change: str, ordinal: bool, points_places: int | None = None
) -> str:
    key_text = _key_text(growth.entity_key)
    # `ordinal`: the input carried a rank position, so the difference reads
    # in places, in words -- see `_places_text`. `change == "relative"`: a
    # fraction of the start value, read in per cent and followed by the
    # stored number, which is what a filter on the result compares against
    # (+31.6% (value 0.3158)). `change == "absolute"`: a plain signed
    # difference in the input's own unit (stated separately, on
    # `unit_line`) -- a percentage format here would misstate an absolute
    # USD or places difference as a rate.
    if ordinal:
        value_text = _places_text(growth.growth_rate)
    elif change == "relative":
        figure = _signed_figure(_per_cent_figure(growth.growth_rate, places=2))
        value_text = f"{figure}% (value {_format_number(growth.growth_rate)})"
    elif points_places is not None:
        # A difference of two values of a per-cent kind, such as two years of a
        # share or of a growth rate, in percentage points.
        value_text = _points_text(growth.growth_rate, places=points_places, signed=True)
    else:
        value_text = _signed_number_text(growth.growth_rate)
    return (
        f"  {key_text}: {value_text} "
        f"({_format_number(growth.value_start)} -> {_format_number(growth.value_end)})"
    )


def render_growth_digest(
    *,
    window_start: str,
    window_end: str,
    entity_by: Sequence[str],
    result: GrowthFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `GrowthFacts` the analysis runner's reply
    states) into the digest text a successful `growth` tool call returns.

    When the input carried `DerivedMarker.ordinal` (a per-period rank's own
    output, or a growth reading one), every entity's own line and the
    `unit:` line both read in places, in words, rather than as a signed
    number or a bare `None` unit -- see `_places_text`. A relative change is
    a fraction of the start value in `RELATIVE_CHANGE_UNIT`, which the
    `unit:` line states before naming the input's unit. Each entity's line
    reads it in per cent and gives the stored fraction beside it, since a
    filter on the result compares the stored fraction.
    """
    entity_by_text = (
        ", ".join(entity_by) if entity_by else "(none -- the whole frame is one entity)"
    )
    header = f"growth: {window_start}..{window_end}, entity_by {entity_by_text}"

    ordinal = bool(derived and derived.get("ordinal"))
    shown = result.entity_growths.shown
    count = result.entity_growths.count
    points_places = (
        _points_places(result.resolved_unit, derived) if result.change == "absolute" else None
    )
    lines = [
        _growth_line(growth, change=result.change, ordinal=ordinal, points_places=points_places)
        for growth in shown
    ]
    entities_block = "\n".join([f"{count} entit(y/ies):", *lines])
    entities_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    if ordinal:
        unit_line = "unit: absolute change (places)"
    elif result.change == "relative":
        # A rate is a fraction of the start value, whatever the input was
        # measured in.
        input_text = (
            f"input in {_unit_text(result.resolved_unit)}"
            if result.resolved_unit is not None
            else "the input declared no unit"
        )
        unit_line = f"unit: {RELATIVE_CHANGE_UNIT} (a fraction of the start value; {input_text})"
    elif result.resolved_unit == PERCENT_UNIT:
        # A difference of two per cent figures, such as two years of a
        # share_of result or a published "% of GDP" series.
        unit_line = "unit: absolute change (percentage points)"
    elif result.resolved_unit == RELATIVE_CHANGE_UNIT or (
        result.resolved_unit is None and derived is not None and derived.get("dimensionless")
    ):
        # The input was a relative growth rate, a fraction in
        # `RELATIVE_CHANGE_UNIT` or, as a runner before that unit wrote it,
        # with none, so a difference of two rates is a fraction too.
        unit_line = (
            "unit: absolute change (a difference of rates stated as fractions: "
            "0.02 is 2 percentage points)"
        )
    else:
        unit_line = f"unit: absolute change ({_unit_text(result.resolved_unit)})"

    sections = [header, entities_block, unit_line]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=_time_line(time)))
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


def _comparison_line(comparison: PeriodComparison, *, points_places: int | None = None) -> str:
    """A compared period's two values and their delta, in percentage points between
    two values of a per-cent kind (`points_places`, `_points_text`)."""
    delta = (
        _format_number(comparison.delta)
        if points_places is None
        else _points_text(comparison.delta, places=points_places)
    )
    return (
        f"  {comparison.time_period}: {_format_number(comparison.left_value)} -> "
        f"{_format_number(comparison.right_value)} (delta {delta})"
    )


def _compared_points_places(left: UnitCell | None, right: UnitCell | None) -> int | None:
    """`_points_places` of a compare's two sides when they share a per-cent-kind unit,
    else `None`."""
    return _points_places(left, None) if left == right else None


def _difference_label(result: CompareFacts) -> str:
    """What an un-keyed `compare` result's StatVar measures, in the order `delta`
    subtracts: right minus left (`_sides_label`)."""
    return _sides_label(result, summed=False, keys=(frozenset(), frozenset()))


def _sum_label(result: SumOfFacts) -> str:
    """What an un-keyed `sum_of` result's StatVar measures, left plus right
    (`_sides_label`)."""
    return _sides_label(result, summed=True, keys=(frozenset(), frozenset()))


def _paired_label(result: PairedFacts, *, summed: bool, on: Mapping[str, str]) -> str:
    """What a paired result's StatVar measures (`_sides_label`), each side's own key
    columns left out of its entities. `on` is the call's canonical pairing, each
    `data`-side column to the other side's, so the data side keys on `on`'s columns
    and the other side on its values, as dfo-apis reads each side's members."""
    data, other = frozenset(on), frozenset(on.values())
    keys = (data, other) if result.data_side == "left" else (other, data)
    return _sides_label(result, summed=summed, keys=keys)


type _SideKeys = tuple[frozenset[str], frozenset[str]]


def _sides_label(result: SidedFacts, *, summed: bool, keys: _SideKeys) -> str:
    """What `result`'s StatVar measures, from two facts read apart: the entity columns
    on which the sides differ (`_differing_entities`), named whenever any does, and
    whether each cell pairs one StatVar with itself (`stat_var_pairing`).

    When every cell does, the label names the StatVars once: "difference in X,
    donor=FRA minus donor=GBR", or "difference in each of 3 StatVars (...)", and a sum
    reads "sum of" with the sides joined by "plus". Otherwise each side is named by
    its StatVars and entities and the verb's operation joins them, "Y (donor=FRA)
    minus X (donor=GBR)". When a side measures more than one StatVar, or some cells
    pair one StatVar with itself, the label adds that each cell pairs one StatVar
    from each side, and how often it is the same one (`_pairing_clause`). A result
    that does not state the count reads per side, which claims nothing it does not
    state.

    `keys` are the left and the right side's key columns, empty for an un-keyed call.
    A side's key varies from member to member by design and each cell names its
    member, so a side states no value of its own key columns, whatever its slice holds
    of them; the other side's narrowing to one value of a column of that name is
    still named. A side left with nothing else to name reads `column=each member`."""
    named_cap = result.caps.named_cap
    left_keys, right_keys = keys
    left = {
        column: value for column, value in result.left_entities.items() if column not in left_keys
    }
    right = {
        column: value for column, value in result.right_entities.items() if column not in right_keys
    }
    columns = _differing_entities(left, right)
    held = [(result.left_stat_vars, left, left_keys), (result.right_stat_vars, right, right_keys)]
    if not summed:
        held.reverse()
    # Each side's text in label order, so its cells are read in the order shown.
    sides = [
        (stat_vars, _entities_text(entities, columns, keys=own))
        for stat_vars, entities, own in held
    ]
    joiner = " plus " if summed else " minus "
    pairing = stat_var_pairing(result)
    if pairing == "all":
        measured = _stat_vars_text(result.left_stat_vars, named_cap=named_cap)
        each = "" if result.left_stat_vars.count == 1 else "each of "
        label = f"{'sum of' if summed else 'difference in'} {each}{measured}"
        if not columns:
            return label
        texts = [text for _, text in sides]
        # One column both sides hold reads bare; anything more is grouped per side.
        if len(columns) > 1 or not (columns[0] in left and columns[0] in right):
            texts = [f"({text})" for text in texts]
        return f"{label}, {joiner.join(texts)}"
    label = joiner.join(
        _stat_vars_text(stat_vars, named_cap=named_cap) + (f" ({text})" if columns else "")
        for stat_vars, text in sides
    )
    return label + _pairing_clause(result, pairing)


def _pairing_clause(result: SidedFacts, pairing: Literal["none", "some"] | None) -> str:
    """What a per-side label adds of how each cell pairs StatVars: nothing for sides
    of one StatVar each that never pair one with itself or do not say, else that each
    cell pairs one StatVar from each side, never the same one or the same one in
    `k of n` cells as the result states."""
    several = max(result.left_stat_vars.count, result.right_stat_vars.count) > 1
    if pairing == "some":
        same = f", the same one in {result.same_stat_var_cell_count} of {cell_count(result)} cells"
    elif pairing == "none" and several:
        same = ", never the same one"
    elif several:
        same = ""
    else:
        return ""
    return f"; each cell pairs one StatVar from each side{same}"


def _differing_entities(
    left_entities: Mapping[str, str], right_entities: Mapping[str, str]
) -> list[str]:
    """The entity columns on which the sides differ, the left side's first: a column
    both hold with a different value on each, or one side alone holds."""
    columns = [
        *left_entities,
        *(column for column in right_entities if column not in left_entities),
    ]
    return [column for column in columns if left_entities.get(column) != right_entities.get(column)]


def _entities_text(
    entities: Mapping[str, str], columns: Sequence[str], *, keys: Collection[str]
) -> str:
    """Each of `columns` as a side holds it: `column=value` with the cell named by
    `_cell`; nothing for one of the side's own key columns `keys`; else `not narrowed
    to one column`, for one the side holds several values of or does not hold at all.
    A side naming none of `columns`, all of them its keys, names each as
    `column=each member`."""
    named = [
        f"{column}={_cell(column, entities[column])}"
        if column in entities
        else f"not narrowed to one {column}"
        for column in columns
        if column in entities or column not in keys
    ]
    return ", ".join(named) or ", ".join(f"{column}=each member" for column in columns)


def _stat_vars_text(refs: Bounded[str], *, named_cap: int) -> str:
    """A side's StatVars: the one it measures, up to `named_cap` named in full beside
    their count, or past it the first and how many more. A list of up to `named_cap`
    is whole under any cap the rule stamps, so every name is shown."""
    if not refs.shown:
        return "no StatVar"
    if refs.count == 1:
        return truncate_value(refs.shown[0])
    if refs.count <= named_cap:
        named = _join_and([truncate_value(ref) for ref in refs.shown[: refs.count]])
    else:
        named = f"{truncate_value(refs.shown[0])} and {refs.count - 1} more"
    return f"{refs.count} StatVars ({named})"


def render_compare_digest(
    *,
    result: CompareFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `CompareFacts` the analysis runner's reply
    states) into the digest text a successful `compare` tool call returns. The label line
    names the result's StatVar by what it subtracts (`_difference_label`)."""
    header = (
        f"compare: {result.intersected_periods.count} intersected period(s) "
        f"(left offered {result.left_periods.count}, right offered {result.right_periods.count})"
    )
    label_line = f"stat_var {result.stat_var}: {_difference_label(result)}"

    # The facts hold the periods of largest delta, in chronological order. The
    # periods of smallest delta are left out, and they are often the direct answer
    # to "in which years did these two match?"
    shown = result.period_comparisons.shown
    count = result.period_comparisons.count
    points_places = _compared_points_places(result.left_resolved_unit, result.right_resolved_unit)
    lines = [_comparison_line(comparison, points_places=points_places) for comparison in shown]
    comparisons_block = "\n".join([f"{count} compared period(s):", *lines])
    comparisons_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    coverage_line = (
        f"period overlap: left {result.left_coverage_fraction:.1%}, "
        f"right {result.right_coverage_fraction:.1%} (share of each side's own offered "
        "periods that the other side also covers)"
    )
    unit_line = (
        f"left unit: {_unit_text(result.left_resolved_unit)}, "
        f"right unit: {_unit_text(result.right_resolved_unit)}"
    )

    sections = [header, label_line, comparisons_block, coverage_line, unit_line]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=_time_line(time)))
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


def _sum_line(entry: PeriodSum) -> str:
    return (
        f"  {entry.time_period}: {_format_number(entry.left_value)} + "
        f"{_format_number(entry.right_value)} = {_format_number(entry.value)}"
    )


def _left_out_block(result: SumOfFacts) -> str:
    """Each period the sum leaves out, the one side reporting it, named by its
    StatVar, and that side's value there, capped at `LIST_CAP` in period order."""
    count = result.left_out.count
    if not count:
        return "left out of the sum: none; both sides report every period"
    measured = {"left": result.left_stat_vars, "right": result.right_stat_vars}
    shown = result.left_out.shown
    lines = [
        f"  {entry.time_period}: not in the sum; only the {entry.side} side "
        f"({_side_refs(measured[entry.side])}) reports it: {_format_number(entry.value)}"
        for entry in shown
    ]
    block = "\n".join([f"{count} period(s) left out of the sum:", *lines])
    if count > len(shown):
        block += f"\n  ... {count - len(shown)} more left out, in period order"
    return block


def _side_refs(refs: Bounded[str]) -> str:
    """A side's first StatVar ref, and how many more it measured."""
    if not refs.shown:
        return "no StatVar"
    more = f" and {refs.count - 1} more" if refs.count > 1 else ""
    return f"{truncate_value(refs.shown[0])}{more}"


def _period_range_text(periods: Bounded[str]) -> str:
    """`first to last` of sorted `periods`, or the one period alone. A list of periods
    shows its first and its latest however it is cut."""
    shown = periods.shown
    return shown[0] if periods.count == 1 else f"{shown[0]} to {shown[-1]}"


def render_sum_of_digest(
    *,
    result: SumOfFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
    heading: str = "sum_of",
) -> str:
    """Render `result` (the `SumOfFacts` the analysis runner's reply
    states) into the digest text a successful `sum_of` tool call returns, opening with `heading`.
    Each period one side alone reports, which the sum leaves out, is named with that
    side and its value there, straight after the label, so a reader keeping only
    the digest's start still has it. The coverage line states the summed
    span and each side's offered span and coverage."""
    header = (
        f"{heading}: {result.intersected_periods.count} period(s) both sides report "
        f"(left offered {result.left_periods.count}, right offered {result.right_periods.count})"
    )
    label_line = f"stat_var {result.stat_var}: {_sum_label(result)}"

    # The facts hold the periods of largest sum, in chronological order, as
    # `render_compare_digest`'s do.
    shown = result.period_sums.shown
    count = result.period_sums.count
    sums_block = "\n".join([f"{count} summed period(s):", *(_sum_line(entry) for entry in shown)])
    sums_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    coverage_line = (
        f"sum over {_period_range_text(result.intersected_periods)}, the periods both sides "
        f"report (left offered {_period_range_text(result.left_periods)}, right "
        f"{_period_range_text(result.right_periods)}); coverage left "
        f"{result.left_coverage_fraction:.1%}, right {result.right_coverage_fraction:.1%}"
    )

    sections = [header, label_line, _left_out_block(result)]
    sections += [sums_block, coverage_line, f"unit: {_unit_text(result.unit)}"]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=_time_line(time)))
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


# The facet axis naming the source a side was read from.
PROVENANCE_AXIS = "provenance"
# The most characters of a digest's first line a `run_steps` step line shows
# (`harness.public_mcp.steps`), so a header puts what must reach it within them.
LEAD_CHARS = 200
# The most characters of each source a header names.
_SOURCE_CHARS = 36
_CUT = "..."


def _two_sources(result: QuotientOfFacts | ShareOfFacts) -> tuple[str, str] | None:
    """The sources (`provenance`) of a two-sided result's numerator and denominator when
    they differ; `None` when they share one or a side states none."""
    numerator, denominator = (
        {pick.axis: pick.ref for pick in picks.shown}.get(PROVENANCE_AXIS)
        for picks in (result.numerator_facet_selections, result.denominator_facet_selections)
    )
    if numerator is None or denominator is None or numerator == denominator:
        return None
    return numerator, denominator


def _source_text(source: str) -> str:
    """`source` on one line, cut to `_SOURCE_CHARS`."""
    text = escape_control_chars(source)
    if len(text) <= _SOURCE_CHARS:
        return text
    return text[: _SOURCE_CHARS - len(_CUT)] + _CUT


def _sources_clause(result: QuotientOfFacts | ShareOfFacts, *, head: str) -> str:
    """The clause a two-sided header puts after `head`, its start, when its sides were
    read from different sources (`_two_sources`), such as a sector's flows over another
    dataset's total, naming each. Empty when they share one, when the names as shown no
    longer tell the sources apart, or when `head` and the clause pass `LEAD_CHARS`: the
    result's warnings then keep the engine's own statement (`_shown_warnings`)."""
    sources = _two_sources(result)
    if sources is None:
        return ""
    numerator, denominator = (_source_text(source) for source in sources)
    clause = f" (numerator from {numerator}, denominator from {denominator})"
    if numerator == denominator or len(head) + len(clause) > LEAD_CHARS:
        return ""
    return clause


def _shown_warnings(result: QuotientOfFacts | ShareOfFacts, *, clause: str) -> tuple[str, ...]:
    """The result's warnings, less the engine's warning that the sides' sources differ
    when the header's `clause` names both (`_sources_clause`): the one that opens with
    that axis and quotes both sources."""
    sources = _two_sources(result)
    if sources is None or not clause:
        return result.warnings
    opening = f"facet {PROVENANCE_AXIS!r} differs"
    return tuple(
        warning
        for warning in result.warnings
        if not (warning.startswith(opening) and all(repr(source) in warning for source in sources))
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


def _dropped_line_covers(exclusion: Exclusion) -> bool:
    """Whether a `share_of` or `quotient_of` digest's own left-out lines
    cover `exclusion`, so its exclusions block leaves the record out. The
    dropped-keys line names the first `NAMED_CAP` unmatched keys and gives
    their count, and an `unmatched_key` record would name the same first
    keys again. The zero-denominator line gives cells and periods and no
    key, so it covers a `zero_denominator` record only when that record names
    no key either; a `share_of` call records none, since it refuses a zero
    denominator."""
    return exclusion.reason == "unmatched_key" or (
        exclusion.reason == "zero_denominator" and not any(exclusion.entities.values())
    )


def _named[T](
    items: Sequence[T], text: Callable[[T], str] = str, *, total: int | None = None
) -> str:
    """Up to `NAMED_CAP` of `items`, each as its `text`, then how many there are in
    all, `total` when `items` is the head of a longer list. Only the items named are
    rendered, so a digest's cells (`digest_cells`) are those it shows."""
    count = len(items) if total is None else total
    named = ", ".join(text(item) for item in items[:NAMED_CAP])
    return f"{named} ({count} total)" if count > NAMED_CAP else named


def _quotient_line(entry: PeriodQuotient) -> str:
    label = f"{_key_text(entry.key)}, {entry.time_period}" if entry.key else entry.time_period
    return (
        f"  {label}: {_format_number(entry.numerator_value)} / "
        f"{_format_number(entry.denominator_value)} = {_format_number(entry.quotient)}"
    )


def _periods_left_out_lines(result: QuotientOfFacts | ShareOfFacts) -> list[str]:
    """A line for the periods one side reports and the other reports under
    no key, and one for the (key, period) pairs one side alone reports under
    a key that has rows, when there are any. A key's one-sided period goes
    to the pairs line when the other side reports that period under another
    key, and to the periods line otherwise, so each is named once. The summary
    states both (`numerator_unmatched_periods`, `numerator_only_periods` and the
    denominator's), so no line is worked out from period lists that may be cut."""
    sides = (
        ("numerator", result.numerator_unmatched_periods, result.numerator_only_periods),
        ("denominator", result.denominator_unmatched_periods, result.denominator_only_periods),
    )
    one_sided = [
        f"only the {side} reports {_named(periods.shown, total=periods.count)}"
        for side, periods, _ in sides
        if periods.count
    ]
    one_sided_pairs = [
        f"only the {side} reports {_named(pairs.shown, _pair_text, total=pairs.count)}"
        for side, _, pairs in sides
        if pairs.count
    ]
    lines = []
    if one_sided:
        lines.append(f"periods left out: {'; '.join(one_sided)}")
    if one_sided_pairs:
        lines.append(f"pairs left out: {'; '.join(one_sided_pairs)}")
    return lines


def _pair_text(pair: OneSidedPair) -> str:
    """A key and the periods one side alone reports under it: the first and the last,
    or the one alone, and how many."""
    span = pair.first if pair.period_count == 1 else f"{pair.first} to {pair.last}"
    return f"{_key_text(pair.key)} {span} ({pair.period_count})"


def _coverage_line(result: QuotientOfFacts | ShareOfFacts, *, keyed: bool) -> str:
    """The periods divided over, each side's offered periods, and each
    side's coverage. A keyed call's coverage counts cells, so a period some
    keys lack lowers it while every period still appears in the ranges."""
    coverage_of = "coverage of (key, period) cells:" if keyed else "coverage"
    return (
        f"divided over {_period_range_text(result.matched_periods)}, the periods both sides "
        f"report (numerator offered {_period_range_text(result.numerator_periods)}, denominator "
        f"{_period_range_text(result.denominator_periods)}); {coverage_of} numerator "
        f"{result.numerator_coverage_fraction:.1%}, denominator "
        f"{result.denominator_coverage_fraction:.1%}"
    )


def _dropped_keys_lines(dropped: Sequence[tuple[str, Bounded[KeyPairs]]]) -> list[str]:
    """A line naming the numerator keys a two-sided result holds no row for,
    each `(why, keys)` of `dropped` that has keys, or no line when none has."""
    named = [
        f"{keys.count} {why} ({_named(keys.shown, _key_text, total=keys.count)})"
        for why, keys in dropped
        if keys.count
    ]
    return [f"numerator keys left out: {'; '.join(named)}"] if named else []


# Why `_dropped_keys_lines` names a key with no denominator group, and one
# sharing no period with its group.
_NO_DENOMINATOR_MATCH = "with no denominator match"
_NO_SHARED_PERIOD = "sharing no period with the denominator"


def _quotient_left_out_lines(result: QuotientOfFacts) -> list[str]:
    """One line for each kind of thing the quotient leaves out, when there is
    any: the periods and pairs `_periods_left_out_lines` names, the
    numerator keys the result holds no row for, by why, and cells whose
    denominator sums to zero."""
    lines = _periods_left_out_lines(result)
    lines += _dropped_keys_lines(
        (
            (_NO_DENOMINATOR_MATCH, result.unmatched_keys),
            (_NO_SHARED_PERIOD, result.keys_without_shared_period),
            (
                "with a zero denominator in every matched period",
                result.keys_with_zero_denominator,
            ),
        )
    )
    if result.zero_denominator_cell_count:
        zero = result.zero_denominator_periods
        periods = _named(zero.shown, total=zero.count)
        lines.append(
            f"zero denominators: {result.zero_denominator_cell_count} matched cell(s) left out, "
            f"the denominator summing to zero there, in {periods}"
        )
    return lines


def _paired_line(cell: PairedCell, *, compare: bool, points_places: int | None = None) -> str:
    """A paired cell's two values and their delta or sum; a delta between two values of
    a per-cent kind in percentage points (`points_places`, `_points_text`)."""
    left, right, value = (
        _format_number(number) for number in (cell.left_value, cell.right_value, cell.value)
    )
    if compare:
        delta = value if points_places is None else _points_text(cell.value, places=points_places)
        return f"  {cell.time_period}: {left} -> {right} (delta {delta})"
    return f"  {cell.time_period}: {left} + {right} = {value}"


def _paired_left_out_lines(result: PairedFacts, *, on: Mapping[str, str]) -> list[str]:
    """A line for the members the result holds no row for, by why, and one for the
    (member, period) pairs one side alone reports, when there are any.

    dfo-apis names a one-sided pair under the `data` side's columns, so the other
    side's pairs are renamed through `on` to that side's own columns, as its
    members with no partner are named."""

    def own(side: str, pair: OneSidedPair) -> OneSidedPair:
        if side == result.data_side:
            return pair
        key = tuple((on.get(column, column), value) for column, value in pair.key)
        return pair.model_copy(update={"key": key})

    dropped = (
        ("of the left side with no partner", result.left_unmatched_keys),
        ("of the right side with no partner", result.right_unmatched_keys),
        ("paired but sharing no period", result.keys_without_shared_period),
    )
    named = [
        f"{keys.count} {why} ({_named(keys.shown, _key_text, total=keys.count)})"
        for why, keys in dropped
        if keys.count
    ]
    lines = [f"members left out: {'; '.join(named)}"] if named else []
    one_sided = [
        f"only the {side} reports "
        f"{_named([own(side, pair) for pair in by_key.shown], _pair_text, total=by_key.count)}"
        for side, by_key in (
            ("left", result.left_only_periods),
            ("right", result.right_only_periods),
        )
        if by_key.count
    ]
    if one_sided:
        lines.append(f"pairs left out: {'; '.join(one_sided)}")
    return lines


# The exclusion reasons whose records `_paired_left_out_lines` states: it names each
# list's first `NAMED_CAP` members and how many there are, and the exclusions
# block would name the same first members (`_EXCLUSION_ENTITY_NAME_CAP`). Every member
# stays in the result's structured `exclusions`.
_PAIRED_LEFT_OUT_REASONS = frozenset({"unmatched_key", "period_unmatched"})


def render_paired_digest(
    *,
    result: PairedFacts,
    verb: str,
    on: Mapping[str, str],
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
    heading: str | None = None,
) -> str:
    """Render `result` (the `PairedFacts` of a `compare` or `sum_of` with `on`) into
    the digest text the call returns, opening with `heading`, else `verb`. `on` is
    the call's canonical pairing, each `data`-side column to the other side's.

    What the result leaves out comes straight after the label
    (`_paired_left_out_lines`), as the keyed `share_of` digest places it. The
    cells follow under their members' keys: the `LIST_CAP` cells of largest
    magnitude across every member, which `PairedFacts.cells` already holds, so
    the shown cells are bounded however many members and periods pair.
    """
    compare = verb == "compare"
    shown = result.cells.shown
    grouped: dict[KeyPairs, list[PairedCell]] = {}
    for cell in shown:
        grouped.setdefault(cell.key, []).append(cell)
    header = (
        f"{heading or verb}: {result.member_count} paired member(s), {result.cells.count} "
        "(member, period) cell(s) both sides report"
    )
    label_line = (
        f"stat_var {result.stat_var}: "
        f"{_paired_label(result, summed=not compare, on=on)}, member by member"
    )
    points_places = (
        _compared_points_places(result.left_resolved_unit, result.right_resolved_unit)
        if compare
        else None
    )
    cells_block = "\n\n".join(
        "\n".join(
            [
                f"{_key_text(key)}:",
                *(
                    _paired_line(cell, compare=compare, points_places=points_places)
                    for cell in cells
                ),
            ]
        )
        for key, cells in grouped.items()
    )
    if (left_out := result.cells.count - len(shown)) > 0:
        cells_block += f"\n  ... {left_out} more cell(s) not shown ({_MAGNITUDE_SELECTION})"
    coverage_line = (
        f"over {_period_range_text(result.intersected_periods)}, the periods paired members "
        f"share (left offered {_period_range_text(result.left_periods)}, right "
        f"{_period_range_text(result.right_periods)}); coverage of (member, period) cells: "
        f"left {result.left_coverage_fraction:.1%}, right {result.right_coverage_fraction:.1%}"
    )
    unit_line = (
        f"left unit: {_unit_text(result.left_resolved_unit)}, "
        f"right unit: {_unit_text(result.right_resolved_unit)}"
        if compare
        else f"unit: {_unit_text(result.unit)}"
    )

    sections = [header, label_line, *_paired_left_out_lines(result, on=on)]
    sections += [cells_block, coverage_line, unit_line]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    sections.extend(
        _artifact_sections(
            exclusions=[
                exclusion
                for exclusion in exclusions
                if exclusion.reason not in _PAIRED_LEFT_OUT_REASONS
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


def _side_text(stat_var: str, unit: UnitCell | None) -> str:
    return f"{truncate_value(stat_var)} (unit: {_unit_text(unit)})"


def render_quotient_of_digest(
    *,
    result: QuotientOfFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
    heading: str = "quotient_of",
) -> str:
    """Render `result` (the `QuotientOfFacts` the analysis runner's reply
    states) into the digest text a successful `quotient_of` tool call returns, opening with
    `heading`.

    Every quotient is a plain number in the composed unit, which the header
    and the quotients' heading both name. What the result leaves out comes
    straight after the label (`_quotient_left_out_lines`), so a reader keeping
    only the digest's start still has it. Quotients are one flat list, each
    line led by its key when the call is keyed, capped by magnitude across
    every (key, period), so a keyed call over many keys and periods stays
    within the same bound as an un-keyed one.
    """
    quotients = result.period_quotients.shown
    count = result.period_quotients.count
    unit_text = _unit_text(result.unit)
    keyed = any(entry.key for entry in quotients)
    counted = (
        f"{result.key_count} key(s), {count} matched (key, period) pair(s)"
        if keyed
        else f"{count} matched period(s)"
    )
    head = f"{heading}: {counted}"
    clause = _sources_clause(result, head=head)
    header = f"{head}{clause}, in {unit_text}"
    label_line = (
        f"stat_var {result.stat_var}: "
        f"{_side_text(result.numerator_stat_var, result.numerator_resolved_unit)} divided by "
        f"{_side_text(result.denominator_stat_var, result.denominator_resolved_unit)}"
    )

    # The facts hold the largest quotients across every (key, period), as
    # `render_share_of_digest`'s hold its shares.
    quotients_block = "\n".join(
        [
            f"{count} quotient(s), numerator / denominator, in {unit_text}:",
            *(_quotient_line(entry) for entry in quotients),
        ]
    )
    quotients_block += _truncation_note(quotients, count, selection=_MAGNITUDE_SELECTION)

    coverage_line = _coverage_line(result, keyed=keyed)

    sections = [header, label_line, *_two_sided_pooled_lines(result)]
    sections += _quotient_left_out_lines(result)
    sections += [quotients_block, coverage_line]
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


def _matched_key_line(matched: MatchedKey) -> str:
    key_text = _key_text(matched.key)
    return (
        f"  {key_text} [{matched.time_period}]: left={_format_number(matched.left_value)}, "
        f"right={_format_number(matched.right_value)}"
    )


def render_join_digest(
    *,
    result: JoinFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `JoinFacts` the analysis runner's reply
    states) into the digest text a successful `join` tool call returns."""
    join_keys_text = (
        ", ".join(
            left if left == right else f"{left}={right}"
            for left, right in zip(
                result.join_keys.shown, result.right_key_columns.shown, strict=True
            )
        )
        or "(none -- time_period only)"
    )
    if not result.join_keys.complete:
        join_keys_text += f" and {result.join_keys.count - len(result.join_keys.shown)} more"
    header = (
        f"join: on {join_keys_text} + time_period, {result.matched_keys.count} matched key(s) "
        f"({result.left_dropped_key_count} left-only, {result.right_dropped_key_count} "
        "right-only, dropped)"
    )

    # `JoinFacts` holds the keys the digest shows, ties broken to the earlier key.
    shown = result.matched_keys.shown
    count = result.matched_keys.count
    lines = [_matched_key_line(matched) for matched in shown]
    matches_block = "\n".join([f"{count} matched key(s):", *lines])
    matches_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    left_unit_text = _unit_text(result.left_resolved_unit)
    right_unit_text = _unit_text(result.right_resolved_unit)
    unit_line = f"left unit: {left_unit_text}, right unit: {right_unit_text}"

    sections = [header, matches_block, unit_line]
    if result.warnings:
        sections.append(result_warnings_block(result.warnings))
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=_time_line(time)))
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


def _filter_row_line(summary: FilterRowSummary) -> str:
    key_text = _key_text(summary.row_key)
    unit_text = _unit_text(summary.unit)
    return f"  {key_text}: {_format_number(summary.value)} [{unit_text}]"


def render_filter_digest(
    *,
    predicate_count: int,
    result: FilterFacts,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
    derived: Mapping[str, object] | None = None,
    exclusions: Sequence[Exclusion] = (),
    time: Time | None = None,
) -> str:
    """Render `result` (the `FilterFacts` the analysis runner's reply
    states) into the digest text a successful `filter` tool call returns."""
    header = (
        f"filter: {predicate_count} predicate(s) applied, {result.kept_row_count}/"
        f"{result.total_row_count} row(s) kept ({result.dropped_row_count} dropped)"
    )

    # Magnitude, not positional: `kept_row_summaries` is ordered by the
    # frame grammar's grain order, not a criterion the caller stated. A
    # predicate filters by a threshold, not by magnitude, so there is no
    # caller-stated ordering to preserve here. `FilterFacts` holds the rows the
    # summary shows.
    shown = result.kept_row_summaries.shown
    count = result.kept_row_summaries.count
    lines = [_filter_row_line(summary) for summary in shown]
    rows_block = "\n".join([f"{count} kept row(s):", *lines])
    rows_block += _truncation_note(shown, count, selection=_MAGNITUDE_SELECTION)

    sections = [header, rows_block]
    sections.extend(_artifact_sections(exclusions=exclusions, time_line=_time_line(time)))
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
    show (`common.breakdown_labels.label_cells`), and no cell the list caps leave out.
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
