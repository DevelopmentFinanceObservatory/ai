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

Every list is capped at `LIST_CAP` entries, following `data_mcp.search.digest`'s
own discipline of bounding the model-facing text while the full result stays
reachable, here by resolving the same `{spec_id, content_version}` pair as a
downstream verb's `frame_ref`. `tests/digest/test_digest_budget.py` catches a leak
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

from collections.abc import Callable, Collection, Mapping, Sequence
from contextvars import ContextVar
from decimal import ROUND_HALF_UP, Context, Decimal
from typing import Literal

from common.mcp.echoed_text import escape_control_chars, truncate_value
from common.reading.breakdown_labels import NO_LABELS, cell_text
from common.reading.lists import joined
from dfo_analysis_engine.artifact import Exclusion, Interval, Time
from dfo_analysis_engine.execution_identity import ExecutionIdentity
from dfo_analysis_engine.place_type import party_roles_on
from dfo_analysis_engine.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from dfo_client_contract.analysis_summary import NAMED_CAP
from dfo_frame_grammar.grammar import UnitCell

from analysis_mcp.opspec.units import unit_name
from analysis_mcp.summary.models import (
    Bounded,
    ExclusionCount,
    KeyPairs,
    OneSidedPair,
    PooledParties,
    QuotientOfFacts,
    ShareOfFacts,
    SidedFacts,
    cell_count,
    stat_var_pairing,
)

# The prefixes of the two lines in the identity block every digest ends with.
# `harness.graph` drops lines starting with either from a plan step's summary.
FRAME_REFERENCE_PREFIX = "frame reference: spec_id="
EXECUTION_IDENTITY_PREFIX = "execution_identity: "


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
    (`common.reading.breakdown_labels.cell_text`)."""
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


def _truncation_note(shown: Sequence[object], total: int, *, selection: str) -> str:
    """A fixed-shape truncation note, at constant cost regardless of the
    true count. A larger candidate pool still changes *which* entries a
    magnitude-selecting renderer keeps, and a wider-magnitude entry costs
    more to render; `tests/digest/test_digest_budget.py`'s truncation-cost gate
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
    clause = f"; {joined(interval.absent, oxford=False)} absent"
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
    `analysis_mcp.frames.resolution.DerivedMarker`), written to the trace by every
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


def _finish_sections(
    sections: Sequence[str],
    *,
    exclusions: Sequence[Exclusion] | None,
    time_line: str | None,
    derived: Mapping[str, object] | None,
    op_spec_hash: str,
    content_version: str,
    execution_identity: ExecutionIdentity,
) -> str:
    """The digest of `sections` followed by the `_artifact_sections`, the `_derived_note`
    when there is one, and the `_identity_block`, joined by blank lines."""
    finished = [*sections, *_artifact_sections(exclusions=exclusions, time_line=time_line)]
    derived_note = _derived_note(derived)
    if derived_note is not None:
        finished.append(derived_note)
    finished.append(
        _identity_block(
            op_spec_hash=op_spec_hash,
            content_version=content_version,
            execution_identity=execution_identity,
        )
    )
    return "\n\n".join(finished)


def _rows(count: int) -> str:
    """How many input rows a line's value sums or ranks over, as "1 row" or "3 rows"."""
    return f"{count} row" if count == 1 else f"{count} rows"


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


def _compared_points_places(left: UnitCell | None, right: UnitCell | None) -> int | None:
    """`_points_places` of a compare's two sides when they share a per-cent-kind unit,
    else `None`."""
    return _points_places(left, None) if left == right else None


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
        named = joined([truncate_value(ref) for ref in refs.shown[: refs.count]], oxford=False)
    else:
        named = f"{truncate_value(refs.shown[0])} and {refs.count - 1} more"
    return f"{refs.count} StatVars ({named})"


def _period_range_text(periods: Bounded[str]) -> str:
    """`first to last` of sorted `periods`, or the one period alone. A list of periods
    shows its first and its latest however it is cut."""
    shown = periods.shown
    return shown[0] if periods.count == 1 else f"{shown[0]} to {shown[-1]}"


# The facet axis naming the source a side was read from.
PROVENANCE_AXIS = "provenance"
# The most characters of a digest's first line a `run_steps` step line shows
# (`harness.public_mcp.tools.steps.run`), so a header puts what must reach it within them.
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


def _side_text(stat_var: str, unit: UnitCell | None) -> str:
    return f"{truncate_value(stat_var)} (unit: {_unit_text(unit)})"
