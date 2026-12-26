"""Renders each verb's result into its own model-facing digest.

The harness reads `structuredContent` in code, so a model only ever sees this digest.
The harness's step runner reads a verb's declared shape and row count out of it, keeps
this digest text as its step's `StepRecord.digest`, and `harness.graph` carries that
into `narrate`'s `step_summaries`. Everything the model needs to act on has to be in
this text: the computed numbers, what is missing and the caveats. The result's own
`{spec_id, content_version}` pair rides in `structuredContent`
(`analysis_mcp.summary.result.VerbResult`), and a `run_steps` answer prints it once
per returned block. Each `render_*_digest` function reads only its own verb's result
facts, as dfo-apis' analysis runner states them in a call's `summary`, never
`frame.rows`. `render_summary_digest` renders a runner summary
(`summary.VerbSummary`) with its verb's renderer.

A digest opens with a plain sentence saying what the result covers. Every number
prints through `common.reading.figures`, its unit inside the figure. Every cell reads
as its label alone where one was read, else as its value (`key_text`). A list prints
whole or not at all: a list the bounded summary holds whole, within `LIST_CAP`, prints
one line per entry; a longer one prints its count and what it varies by
(`cut_list_sentence`). A ranking prints its head in rank order, since rank order is
what the caller asked for, and says the data holds the rest. What a result leaves out
prints as one sentence per reason with its count (`exclusions_sentences`), missing
periods as one sentence (`missing_periods_sentence`), and coverage only below full.

Studio's verb calls ask for lists as counts (`DigestLists`, read from the request's
`_meta` by `analysis_mcp.runner.pipeline`): each list prints its heading and totals
without its lines, except a limited ranking within both of the request's bounds. The digest
of a `/v2` calculation (`analysis_mcp.derive.answer`) keeps the lines that state its figures
and declares where they sit, and the caller cuts them to its own bound.
A digest still past `DIGEST_MAX_CHARS` renders as its header.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from common.apis.move_facts import MoveFacts
from common.mcp.echoed_text import MAX_LABEL_CHARS, escape_control_chars, truncate_value
from common.reading.breakdown_labels import NO_LABELS
from common.reading.figures import (
    Printed,
    SeriesPoint,
    UnitReading,
    printed_operands,
    series_summary,
    unit_reading,
)
from common.reading.figures import printed as printed_figure
from common.reading.lists import joined
from common.reading.role_nouns import MEMBER_NOUNS, role_nouns
from dfo_analysis_engine.run.artifact import Exclusion, Interval, Time
from dfo_analysis_engine.vocabulary.place_type import party_roles_on
from dfo_analysis_engine.vocabulary.unit_refs import PERCENT_UNIT, RELATIVE_CHANGE_UNIT
from dfo_client_contract.analysis_summary import LIST_CAP, NAMED_CAP
from dfo_frame_grammar.grammar import UnitCell
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from analysis_mcp.summary.models import (
    Bounded,
    ExclusionCount,
    KeyPairs,
    OneSidedPair,
    PooledParties,
    QuotientOfFacts,
    SeriesPoints,
    ShareOfFacts,
    SidedFacts,
    cell_count,
    stat_var_pairing,
)

# The label `cell_name` names a cell by, from `render_summary_digest`'s labels while it renders.
cell_label: ContextVar[Callable[[str, str], str | None]] = ContextVar(
    "cell_label", default=NO_LABELS.label
)


# ----------------------------------------------------------------------------
# How lists print


class DigestLists(BaseModel):
    """How a caller asks a digest to print its lists, sent on a verb call's request
    `_meta` under `common.mcp.meta_keys.DIGEST_LISTS_META_KEY`. `lines="counts"` prints
    each list's heading and totals without its lines, except a limited ranking of at
    most `whole_ranking_rows` rows whose lines fit `whole_ranking_chars`, and the figures of a
    `/v2` calculation (`analysis_mcp.derive.answer.DerivedAnswer`)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    lines: Literal["counts", "all"] = "all"
    whole_ranking_rows: int = Field(default=0, ge=0)
    whole_ranking_chars: int = Field(default=0, ge=0)

    @classmethod
    def of(cls, stated: object) -> DigestLists | None:
        """`stated`, a request's `_meta` value, as `DigestLists`; `None` for none or
        for one outside this shape."""
        if not isinstance(stated, Mapping):
            return None
        try:
            return cls.model_validate(stated)
        except ValidationError:
            return None


_digest_lists: ContextVar[DigestLists | None] = ContextVar("digest_lists", default=None)


@contextmanager
def listing(lists: DigestLists | None) -> Generator[None]:
    """Render the digests within the block with their lists as `lists` asks."""
    token = _digest_lists.set(lists)
    try:
        yield
    finally:
        _digest_lists.reset(token)


def counts_only() -> bool:
    """Whether the caller asked for each list's heading and totals alone."""
    lists = _digest_lists.get()
    return lists is not None and lists.lines == "counts"


def whole_ranking_kept(rows: int, lines: Sequence[str]) -> bool:
    """Whether a limited ranking's `lines`, `rows` of them, print under `counts_only`:
    within both of the caller's bounds."""
    lists = _digest_lists.get()
    if lists is None:
        return True
    return rows <= lists.whole_ranking_rows and len("\n".join(lines)) <= lists.whole_ranking_chars


# The move facts over the result the digest now renders (`summary.VerbSummary.move_facts`),
# which a cut list reads its per-column counts from.
_move_facts: ContextVar[MoveFacts | None] = ContextVar("digest_move_facts", default=None)


@contextmanager
def stating_move_facts(facts: MoveFacts | None) -> Generator[None]:
    """Render within the block with `facts` as the result's move facts."""
    token = _move_facts.set(facts)
    try:
        yield
    finally:
        _move_facts.reset(token)


# ----------------------------------------------------------------------------
# Caveats


# The heading of the section listing the caveats a verb's result states
# (`result_warnings_block`).
RESULT_WARNINGS_HEADING = "warnings:"
RESULT_WARNING_BULLET = "  - "

# The caveats the digest rendering now lists (`stating_caveats`), `None` outside one.
_stated_caveats: ContextVar[list[str] | None] = ContextVar("stated_caveats", default=None)


def result_warnings_block(warnings: Sequence[str], *, limit: int = MAX_LABEL_CHARS) -> str:
    """The section of a digest listing `warnings`, the caveats a verb's result states,
    such as a facet `compare` chose on its own, each on one line, capped at `limit`
    characters (`truncate_value`). Inside `stating_caveats` the lines it lists are its caveats."""
    lines = [truncate_value(warning, limit=limit) for warning in warnings]
    if (stated := _stated_caveats.get()) is not None:
        stated[:] = lines
    return "\n".join(
        [RESULT_WARNINGS_HEADING, *(f"{RESULT_WARNING_BULLET}{line}" for line in lines)]
    )


@contextmanager
def stating_caveats() -> Generator[list[str]]:
    """The caveats the digest rendered within the block lists under its `warnings:`
    heading, as `result_warnings_block` writes them, filled as it renders: the analysis
    runner carries them in `_meta` (`common.mcp.meta_keys.RESULT_CAVEATS_META_KEY`), so
    a `run_steps` step line names them for a step whose digest the answer leaves out.
    A digest rendered again in place of one past `DIGEST_MAX_CHARS` lists its own
    (`forget_caveats`)."""
    stated: list[str] = []
    token = _stated_caveats.set(stated)
    try:
        yield stated
    finally:
        _stated_caveats.reset(token)


def forget_caveats() -> None:
    """Forget the caveats a digest dropped in favour of another listed, inside
    `stating_caveats`."""
    if (stated := _stated_caveats.get()) is not None:
        stated.clear()


# ----------------------------------------------------------------------------
# Cells, nouns and counts


def cell_name(column: str, value: str) -> str:
    """The text of the cell `value` of `column`: its label alone where one was read
    (`cell_label`), else the value, escaped and capped."""
    label = cell_label.get()(column, value)
    return truncate_value(value if label is None else label)


# Follows a rank key pair whose party the frame's `{role}_party_class` column marks
# `private`, a member or a whole total alike (`dfo_analysis_engine.kernel.common.private_parties`).
PRIVATE_TAG = " (private)"


def key_text(
    key: Sequence[tuple[str, str]], *, private: frozenset[tuple[str, str]] = frozenset()
) -> str:
    """An entity or group key as its cells' labels (`cell_name`), `separated`, each pair
    in `private` followed by `PRIVATE_TAG`. An empty key reads "all rows"."""
    if not key:
        return "all rows"
    return separated(
        [
            f"{cell_name(column, value)}{PRIVATE_TAG if (column, value) in private else ''}"
            for column, value in key
        ]
    )


def separated(texts: Sequence[str]) -> str:
    """`texts` joined by commas, or by semicolons when one of them holds a comma, so a
    label such as "Gavi, the Vaccine Alliance" reads as one."""
    return ("; " if any("," in text for text in texts) else ", ").join(texts)


def listed(items: Sequence[str], *, conjunction: Literal["and", "or"] = "and") -> str:
    """`items` as an English list (`common.reading.lists.joined`), in their order, or,
    when one of them holds a comma, separated by semicolons: "Gavi, the Vaccine
    Alliance; International Development Association; or Germany"."""
    if not any("," in item for item in items) or len(items) < 2:
        return joined(items, conjunction=conjunction)
    return f"{'; '.join(items[:-1])}; {conjunction} {items[-1]}"


# The origin-axis party roles: CRS's `financingProvider` and IATI's `financingExtender`,
# the agency that extends the funds.
ORIGIN_ROLES = party_roles_on("origin")
_PERIOD_COLUMN = "time_period"
_STAT_VAR_COLUMN = "stat_var"


def column_nouns(column: str) -> tuple[str, str]:
    """The singular and plural nouns a key column's members are called by: `period`
    for the period, `measure` for the StatVar, a flow role's nouns (`role_nouns`:
    `provider` for an origin role, `recipient` for a destination role, `place` for
    `observationAbout`), else the column's values under the name the call gave it."""
    if column == _STAT_VAR_COLUMN:
        return "measure", "measures"
    if column == _PERIOD_COLUMN:
        return "period", "periods"
    nouns = role_nouns(column)
    if nouns != MEMBER_NOUNS:
        return nouns
    return f"{column} value", f"{column} values"


def counted(count: int, nouns: tuple[str, str], *, qualifier: str = "") -> str:
    """`3 providers`, `1 provider`, or `3 listed providers` with `qualifier` `listed `."""
    return f"{count:,} {qualifier}{nouns[count != 1]}"


def period_nouns(labels: Sequence[str]) -> tuple[str, str]:
    """`year` and `years` when every label of `labels` is a year, else `period`."""
    if labels and all(len(label) == 4 and label.isdigit() for label in labels):
        return "year", "years"
    return "period", "periods"


def span_text(first: str, last: str) -> str:
    """`2010 to 2023`, or the one period."""
    return first if first == last else f"{first} to {last}"


def period_range_text(periods: Bounded[str]) -> str:
    """`first to last` of sorted `periods`, or the one period alone. A list of periods
    shows its first and its latest however it is cut."""
    shown = periods.shown
    if not shown:
        return "no period"
    return span_text(shown[0], shown[-1])


def _axes(columns: Sequence[str], *, by_period: bool) -> list[tuple[str, int | None]]:
    """Each axis a cut list varies by, with its count from the result's move facts
    where they state one."""
    facts = _move_facts.get()
    roles = {role.column: role.count for role in (facts.roles or ())} if facts is not None else {}
    axes: list[tuple[str, int | None]] = [
        (column_nouns(column)[0], roles.get(column))
        for column in columns
        if column != _PERIOD_COLUMN
    ]
    if by_period or _PERIOD_COLUMN in columns:
        axes.append(("period", facts.periods.count or None if facts is not None else None))
    return axes


def _axes_phrase(axes: Sequence[tuple[str, int | None]]) -> str:
    parts = [f"{noun} ({count:,})" if count else noun for noun, count in axes]
    return f"by {joined(parts)}" if parts else ""


def axes_text(columns: Sequence[str], *, by_period: bool = False) -> str:
    """What a cut list varies by: `by provider (29) and year (5)`, each count from the
    result's move facts where it states one."""
    return _axes_phrase(_axes(columns, by_period=by_period))


def cut_list_sentence(
    count: int, nouns: tuple[str, str], *, columns: Sequence[str], by_period: bool = False
) -> str:
    """The sentence a list too long to print reads as: its count, what it varies by, and
    the calls that show it. The sentence states the count once. An axis of one value
    beside others is left out, since the list does not vary along it. An axis with one
    value per entry of the list is named without its count (`120 means, by period`), or
    left out where the list's noun names it (`30 reporter values`, `22 reporter values,
    by period (3)`)."""
    axes = _axes(columns, by_period=by_period)
    if len(axes) > 1:
        axes = [axis for axis in axes if axis[1] != 1] or axes[:1]
    axes = [
        (noun, None if axis_count == count else axis_count)
        for noun, axis_count in axes
        if not (axis_count == count and noun == nouns[0])
    ]
    axes = _axes_phrase(axes)
    head = f"{counted(count, nouns)}, {axes}" if axes else counted(count, nouns)
    return f"{head}. top_n ranks them and chart draws them."


def list_prints(listed: Bounded[Any]) -> bool:
    """Whether a list prints line by line: held whole, within `LIST_CAP`, and the caller
    did not ask for counts."""
    return listed.complete and listed.count <= LIST_CAP and not counts_only()


def stated_series_text[T](
    points: SeriesPoints[T],
    *,
    point: Callable[[T], SeriesPoint],
    unit: UnitReading,
    label: str | None = None,
    relative: bool = True,
) -> str:
    """A series as its stated points read (`series_summary`), whatever the cut of its
    list keeps: each entry read as a point of the series by `point`, so the four
    periods are the ones the rule selected on exact values and their figures print as
    one set at one precision."""
    return series_summary(
        first=point(points.first),
        latest=point(points.latest),
        lowest=point(points.lowest),
        highest=point(points.highest),
        unit=unit,
        label=label,
        relative=relative,
    )


# ----------------------------------------------------------------------------
# Units


def unit_of(unit: UnitCell | None, derived: Mapping[str, object] | None = None) -> UnitReading:
    """How a value in `unit` prints. A value with no unit on a `dimensionless` input is
    a relative change stated without its unit, so it reads as one. `derived` is the
    result's marker, which also carries any flag the verb set on its own result, so a
    caller passes it only for values whose verb sets no `dimensionless` flag itself."""
    if unit is None and derived is not None and derived.get("dimensionless"):
        return unit_reading(RELATIVE_CHANGE_UNIT)
    return unit_reading(unit)


def points_unit(unit: UnitReading) -> tuple[UnitReading, float, str]:
    """How a difference of two values in `unit` prints: a per cent or a relative change
    as a plain number of percentage points, with the scale that turns it into them and
    the word that follows it; any other unit in itself."""
    if unit.kind == "percent":
        return unit_reading(None), 1.0, " percentage points"
    if unit.kind == "relative_change":
        return unit_reading(None), 100.0, " percentage points"
    return unit, 1.0, ""


def shared_unit(left: UnitCell | None, right: UnitCell | None) -> UnitReading:
    """How a value comparing the sides reads: their unit when they share one, else as
    a plain number."""
    return unit_reading(left) if left == right else unit_reading(None)


# ----------------------------------------------------------------------------
# Pooled parties

_MEMBER_NOUNS: dict[str, tuple[str, str]] = dict.fromkeys(ORIGIN_ROLES, ("provider", "providers"))
OTHER_MEMBER_NOUNS = ("party", "parties")
_PRIVATE_MEMBER_NOUNS: dict[str, tuple[str, str]] = dict.fromkeys(
    ORIGIN_ROLES, ("private donor", "private donors")
)
_OTHER_PRIVATE_MEMBER_NOUNS = ("private party", "private parties")
_WHOLE_TOTAL_NOUNS: dict[str, tuple[str, str]] = dict.fromkeys(
    ORIGIN_ROLES, ("whole total of providers", "whole totals of providers")
)
_WHOLE_TOTALS = ("whole total", "whole totals")
_PRIVATE_TOTAL_NOUNS: dict[str, tuple[str, str]] = dict.fromkeys(
    ORIGIN_ROLES, ("total of private donors", "totals of private donors")
)
_OTHER_PRIVATE_TOTAL_NOUNS = ("private total", "private totals")


def _pool_text(pooled: PooledParties, *, qualifier: str = "") -> str:
    """`3 providers`, `2 whole totals of providers`, or `1 whole total and 1 provider`: the
    parties a sum pooled, members and whole totals counted apart."""
    members = pooled.count - pooled.total_count
    member_nouns = _MEMBER_NOUNS.get(pooled.role, OTHER_MEMBER_NOUNS)
    if not pooled.total_count:
        return counted(members, member_nouns, qualifier=qualifier)
    if not members:
        nouns = _WHOLE_TOTAL_NOUNS.get(pooled.role, _WHOLE_TOTALS)
        return counted(pooled.count, nouns, qualifier=qualifier)
    totals = counted(pooled.total_count, _WHOLE_TOTALS, qualifier=qualifier)
    return f"{totals} and {counted(members, member_nouns)}"


def _private_count_text(pooled: PooledParties, count: int) -> str:
    """`24 private donors`, `1 total of private donors`, or both joined: the `count` private
    parties a sum pooled, whole totals first."""
    totals = pooled.private_total_count or 0
    parts = []
    if totals:
        parts.append(
            counted(totals, _PRIVATE_TOTAL_NOUNS.get(pooled.role, _OTHER_PRIVATE_TOTAL_NOUNS))
        )
    if count - totals:
        parts.append(
            counted(
                count - totals,
                _PRIVATE_MEMBER_NOUNS.get(pooled.role, _OTHER_PRIVATE_MEMBER_NOUNS),
            )
        )
    return " and ".join(parts)


def _private_clause(pooled: PooledParties, count: int, *, unit: UnitReading) -> str:
    """`24 private donors (US$311.4 million)`: the `count` private parties a sum pooled and
    their value, over the periods when the sum spans several."""
    if pooled.private_value is None:
        return _private_count_text(pooled, count)
    value = printed_figure(pooled.private_value, unit=unit).text
    over = f" over {pooled.periods} periods" if pooled.periods > 1 else ""
    return f"{_private_count_text(pooled, count)} ({value}{over})"


def private_lines(pooled: Sequence[PooledParties], *, subject: str, unit: UnitReading) -> list[str]:
    """One line per pooled role that held private parties: `subject` is the sum the line
    describes, and the private parties are in it because they sum like any other. A role whose
    frame carries no class column gets no line."""
    return [
        f"{subject} of {_pool_text(entry)} includes "
        f"{_private_clause(entry, entry.private_count, unit=unit)}."
        for entry in pooled
        if entry.private_count
    ]


def unshown_pools_lines(pooled: Bounded[PooledParties], *, subject: str) -> list[str]:
    """The line counting the pooled roles a cut `pooled` does not show, so `private_lines`
    over its shown roles never reads as every role the sum pooled; no line when it is whole."""
    if pooled.complete:
        return []
    more = counted(pooled.count - len(pooled.shown), ("role", "roles"))
    return [f"{subject} pools {more} more, not described here."]


def two_sided_pooled_lines(
    result: QuotientOfFacts | ShareOfFacts, *, keyed_roles: frozenset[str] = frozenset()
) -> list[str]:
    """The private-party lines of a two-input verb's sums. A denominator that pools a role the
    numerator is keyed by ("each donor's share") divides by the sum of the listed parties, and
    says so, whether or not private parties are among them."""
    words = two_input_words(result)
    part_unit = unit_reading(result.numerator_resolved_unit)
    whole_unit = unit_reading(result.denominator_resolved_unit)
    lines = [
        *private_lines(
            result.numerator_pooled.shown, subject=f"The {words.part}'s sum", unit=part_unit
        ),
        *unshown_pools_lines(result.numerator_pooled, subject=f"The {words.part}'s sum"),
    ]
    listed = [entry for entry in result.denominator_pooled.shown if entry.role in keyed_roles]
    for entry in listed:
        text = f"Shares are of the sum of the {_pool_text(entry, qualifier='listed ')}"
        if entry.private_count:
            text += f", which includes {_private_count_text(entry, entry.private_count)}"
        lines.append(f"{text}.")
    lines.extend(
        private_lines(
            [entry for entry in result.denominator_pooled.shown if entry not in listed],
            subject=f"The {words.whole}'s sum",
            unit=whole_unit,
        )
    )
    lines.extend(unshown_pools_lines(result.denominator_pooled, subject=f"The {words.whole}'s sum"))
    return lines


# ----------------------------------------------------------------------------
# What a result leaves out

# `entity_not_selected` and `period_unmatched` are left out: a caller's own `entity`
# binding asked for those rows to go, and an unmatched period already reads in the
# verb's own overlap sentence. `beyond_limit` is the ranking's heading.
_DIGEST_HIDDEN_EXCLUSION_REASONS = frozenset(
    {"entity_not_selected", "period_unmatched", "beyond_limit"}
)

# Each reason's sentence, from the count it states, the nouns of what it counts and the
# window: `{n}` the count with its noun, `{plural}` the role's plural noun.
_EXCLUSION_SENTENCES: dict[str, tuple[str, str]] = {
    # reason: (sentence for one, sentence for several)
    "party_total": (
        "{n}, which adds up {plural} already listed, is left out.",
        "{n}, which add up {plural} already listed, are left out.",
    ),
    "party_residual": (
        "{n} of unallocated funds is left out of a ranking of members.",
        "{n} of unallocated funds are left out of a ranking of members.",
    ),
    "endpoint_missing": (
        "{n} had no value at {ends}, so no change is given for it.",
        "{n} had no value at {ends}, so no change is given for them.",
    ),
    "zero_or_sign_crossing_base": (
        "{n} started at zero or crossed zero, so no relative change is given for it.",
        "{n} started at zero or crossed zero, so no relative change is given for them.",
    ),
    "unit_unbound": ("{n} with no unit is left out.", "{n} with no unit are left out."),
    "unit_not_selected": (
        "{n} in another unit is left out.",
        "{n} in another unit are left out.",
    ),
    "outside_window": (
        "{n} outside the window is left out.",
        "{n} outside the window are left out.",
    ),
    "non_finite": (
        "{n} could not be computed and is left out.",
        "{n} could not be computed and are left out.",
    ),
    "predicate": ("{n} did not pass the filter.", "{n} did not pass the filter."),
    "unmatched_key": (
        "{n} had no match on the other side and is left out.",
        "{n} had no match on the other side and are left out.",
    ),
    "zero_denominator": (
        "{n} had a denominator of zero, so no figure is given for it.",
        "{n} had a denominator of zero, so no figure is given for them.",
    ),
}
_GROUP_TOTALS = ("group total", "group totals")
_RESIDUALS = ("residual", "residuals")
_ROWS = ("row", "rows")


def _exclusion_sentence(
    reason: str,
    side: str | None,
    *,
    entities: Collection[tuple[str, str]],
    truncated: bool = False,
    rows: int,
    ends: str,
) -> str:
    """One reason's sentence: how many distinct `entities` it names, in their role's
    nouns, else how many `rows`, and why. `truncated` entities are the first
    `dfo_analysis_engine.run.artifact.ENTITY_CAP` of a role's, so their count reads as a floor
    ("At least 20 residuals")."""
    roles = {role for role, _ in entities}
    role = next(iter(roles)) if len(roles) == 1 else None
    plural = column_nouns(role)[1] if role is not None else "members"
    if entities:
        count = len(entities)
        nouns = column_nouns(role) if role is not None else ("member", "members")
    else:
        count, nouns = rows, _ROWS
    if reason == "party_total":
        nouns = _GROUP_TOTALS
    elif reason == "party_residual":
        nouns = _RESIDUALS
    templates = _EXCLUSION_SENTENCES.get(reason)
    n = counted(count, nouns)
    if truncated and entities:
        n = f"at least {n}"
    if templates is None:
        # A reason this service does not word is named as dfo-apis states it.
        sentence = f"{n} {'is' if count == 1 else 'are'} left out ({reason})."
    else:
        sentence = templates[count != 1].format(n=n, plural=plural, ends=ends)
    if side is None:
        return sentence[0].upper() + sentence[1:]
    return f"On the {side} side, {sentence}"


def exclusions_sentences(
    exclusions: Sequence[Exclusion] | None,
    exclusion_counts: Sequence[ExclusionCount] | None = None,
    *,
    window: tuple[str, str] | None = None,
) -> list[str]:
    """One sentence per reason and side a result left rows out for, with its count and
    why, naming no entity. A minimal header states `exclusion_counts` alone, rows per
    reason and side. `window` names the ends a change reads between."""
    ends = f"{window[0]} or {window[1]}" if window else "the start or the end of the window"
    if exclusions is None:
        return [
            _exclusion_sentence(entry.reason, entry.side, entities=(), rows=entry.rows, ends=ends)
            for entry in exclusion_counts or ()
            if entry.reason not in _DIGEST_HIDDEN_EXCLUSION_REASONS
        ]
    by_group: dict[tuple[str, str | None], list[Exclusion]] = {}
    for exclusion in exclusions:
        if exclusion.reason in _DIGEST_HIDDEN_EXCLUSION_REASONS:
            continue
        # A zero denominator leaves out the same cells on both sides, so it is stated
        # once, for neither side, its rows counted on the side stating the most.
        side = None if exclusion.reason == "zero_denominator" else exclusion.side
        by_group.setdefault((exclusion.reason, side), []).append(exclusion)

    def rows(group: list[Exclusion]) -> int:
        per_side: dict[str | None, int] = {}
        for exclusion in group:
            per_side[exclusion.side] = per_side.get(exclusion.side, 0) + exclusion.rows
        return max(per_side.values())

    return [
        _exclusion_sentence(
            reason,
            side,
            entities={
                (role, value)
                for exclusion in group
                for role, values in exclusion.entities.items()
                for value in values
            },
            truncated=any(exclusion.entities_truncated for exclusion in group),
            rows=rows(group),
            ends=ends,
        )
        for (reason, side), group in by_group.items()
    ]


def missing_periods_sentence(time: Time | None) -> str | None:
    """`No data for 2016 and 2019.`, or past `NAMED_CAP` periods `No data for 7 years
    between 2001 and 2014.`: the periods inside the result's span it holds no row for,
    bounded by the first and last of them when the result lists them all, else by the
    span. `None` when every period is present or the result does not say."""
    if not isinstance(time, Interval) or time.contiguous is not False:
        return None
    absent = list(time.absent)
    count = max(time.absent_count, len(absent))
    if not absent:
        return None
    nouns = period_nouns(absent)
    whole = count == len(absent)
    if count <= NAMED_CAP and whole:
        return f"No data for {joined(absent)}."
    first, last = (absent[0], absent[-1]) if whole else (time.start, time.end)
    return f"No data for {counted(count, nouns)} between {first} and {last}."


def derived_note(derived: Mapping[str, object] | None) -> str | None:
    """The sentence saying the values are rank positions, when the result's derived
    marker says so (`analysis_mcp.frames.resolution.DerivedMarker`); `None` otherwise."""
    if derived and derived.get("ordinal"):
        return "Values are rank positions, so a ratio or relative change of them means nothing."
    return None


def unit_sentence(units: Sequence[UnitReading]) -> str | None:
    """`Values are in constant 2020 prices, euros.`: the units whose figures do not
    carry their whole reading, a money unit's price basis or a composed unit's
    denominator, which a symbol alone leaves out. `None` when every figure reads whole."""
    labels = list(
        dict.fromkeys(
            truncate_value(unit.label)
            for unit in units
            if unit.label
            and (
                unit.kind in ("other", "rate")
                or (unit.kind == "money" and unit.label != unit.currency_noun)
            )
        )
    )
    return f"Values are in {joined(labels)}." if labels else None


def finish_sections(
    sections: Sequence[str],
    *,
    exclusions: Sequence[Exclusion] | None,
    time: Time | None,
    derived: Mapping[str, object] | None,
    window: tuple[str, str] | None = None,
    units: Sequence[UnitReading] = (),
) -> str:
    """The digest of `sections` followed by the `unit_sentence` of `units`, what the
    result leaves out (`exclusions_sentences`, `missing_periods_sentence`) and the
    `derived_note`, each section a line of its own."""
    finished = [section for section in sections if section]
    if (stated := unit_sentence(units)) is not None:
        finished.append(stated)
    finished.extend(exclusions_sentences(exclusions, window=window))
    if (missing := missing_periods_sentence(time)) is not None:
        finished.append(missing)
    if (note := derived_note(derived)) is not None:
        finished.append(note)
    return "\n".join(finished)


# ----------------------------------------------------------------------------
# Two sides


type _SideKeys = tuple[frozenset[str], frozenset[str]]


@dataclass(frozen=True)
class SideNames:
    """How each side of a two-sided result is named: `left` and `right` by the entity
    cells they differ on, or "the left side" and "the right side"; `label` the
    operation in words, such as "Uganda minus Kenya (right minus left)"."""

    left: str
    right: str
    label: str


# The most characters a side's name takes where a line names it beside a value; past
# it the line names the side "the left side" or "the right side" and only the heading
# reads the names whole (`short_sides`).
_SIDE_NAME_CHARS = 40


def short_sides(names: SideNames) -> SideNames:
    """`names` for the lines after a heading: as they are when both are short, else
    "the left side" and "the right side", the heading's `label` kept whole."""
    if max(len(names.left), len(names.right)) <= _SIDE_NAME_CHARS:
        return names
    return SideNames(left="the left side", right="the right side", label=names.label)


def sentence_case(text: str) -> str:
    """`text` opening a sentence: "the right side" upper-cased, a name as it is, since a
    place or an id keeps its own case."""
    return "T" + text[1:] if text.startswith("the ") else text


def side_names(result: SidedFacts, *, summed: bool, keys: _SideKeys) -> SideNames:
    """What `result` measures, from two facts read apart: the entity columns on which
    the sides differ (`_differing_entities`), each side named by its cells there, and
    whether each cell pairs one StatVar with itself (`stat_var_pairing`).

    When every cell does, the sides read by their cells alone: "Uganda minus Kenya
    (right minus left)", or for a sum "Kenya plus Uganda". Otherwise, or when the result
    does not say, each side is named by its StatVars beside its cells, since the cells
    alone may not tell what each side measures.

    `keys` are the left and the right side's key columns, empty for an un-keyed call.
    A side's key varies from member to member by design, so a side states no value of
    its own key columns; a side left with nothing else to name reads `each provider`."""
    named_cap = result.caps.named_cap
    left_keys, right_keys = keys
    left = {
        column: value for column, value in result.left_entities.items() if column not in left_keys
    }
    right = {
        column: value for column, value in result.right_entities.items() if column not in right_keys
    }
    columns = _differing_entities(left, right)
    left_text = _entities_text(left, columns, keys=left_keys)
    right_text = _entities_text(right, columns, keys=right_keys)
    pairing = stat_var_pairing(result)
    # A result that does not say how its cells pair names each side's StatVars.
    if pairing != "all":
        left_text = _with_stat_vars(result.left_stat_vars, left_text, named_cap=named_cap)
        right_text = _with_stat_vars(result.right_stat_vars, right_text, named_cap=named_cap)
    if not (left_text or right_text):
        label = "Left plus right" if summed else "Right minus left"
        return SideNames(left="the left side", right="the right side", label=label)
    left_text = left_text or "the left side"
    right_text = right_text or "the right side"
    if summed:
        return SideNames(left=left_text, right=right_text, label=f"{left_text} plus {right_text}")
    return SideNames(
        left=left_text,
        right=right_text,
        label=f"{right_text} minus {left_text} (right minus left)",
    )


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
    """Each of `columns` as a side holds it: its cell's label (`cell_name`); nothing for one
    of the side's own key columns `keys`; else `all providers`, for one the side holds
    several values of or does not hold at all. A side naming none of `columns`, all of
    them its keys, names each as `each provider`."""
    named = [
        cell_name(column, entities[column])
        if column in entities
        else f"all {column_nouns(column)[1]}"
        for column in columns
        if column in entities or column not in keys
    ]
    if named:
        return separated(named)
    return ", ".join(f"each {column_nouns(column)[0]}" for column in columns)


def _with_stat_vars(refs: Bounded[str], text: str, *, named_cap: int) -> str:
    """A side named by its StatVars, with its cells in brackets when it has any."""
    measured = _stat_vars_text(refs, named_cap=named_cap)
    return f"{measured} ({text})" if text else measured


def _stat_vars_text(refs: Bounded[str], *, named_cap: int) -> str:
    """A side's StatVars: the one it measures, up to `named_cap` named in full, or past it
    how many it measures."""
    if not refs.shown:
        return "no measure"
    if refs.count == 1:
        return truncate_value(refs.shown[0].removeprefix("dcid:"))
    if refs.count <= named_cap:
        return joined([truncate_value(ref.removeprefix("dcid:")) for ref in refs.shown])
    return f"{refs.count} measures"


def pairing_sentence(result: SidedFacts) -> str | None:
    """How often a cell pairs one StatVar with itself, when the sides measure several
    and the result says some or none; `None` otherwise."""
    pairing = stat_var_pairing(result)
    if pairing == "none":
        return "The two sides measure different things in every cell."
    if pairing != "some":
        return None
    return (
        f"The two sides measure the same thing in {result.same_stat_var_cell_count} of "
        f"{cell_count(result)} cells."
    )


# ----------------------------------------------------------------------------
# Two-input verbs (share_of, quotient_of)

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
    text = escape_control_chars(source.removeprefix("dc/base/"))
    if len(text) <= _SOURCE_CHARS:
        return text
    return text[: _SOURCE_CHARS - len(_CUT)] + _CUT


def sources_clause(result: QuotientOfFacts | ShareOfFacts, *, head: str) -> str:
    """The clause a two-sided header puts after `head`, its start, when its sides were
    read from different sources (`_two_sources`), naming each. Empty when they share
    one, when the names as shown no longer tell the sources apart, or when `head` and
    the clause pass `LEAD_CHARS`: the result's warnings then keep the engine's own
    statement (`shown_warnings`)."""
    sources = _two_sources(result)
    if sources is None:
        return ""
    numerator, denominator = (_source_text(source) for source in sources)
    words = two_input_words(result)
    clause = f" (the {words.part} from {numerator}, the {words.whole} from {denominator})"
    if numerator == denominator or len(head) + len(clause) > LEAD_CHARS:
        return ""
    return clause


def shown_warnings(result: QuotientOfFacts | ShareOfFacts, *, clause: str) -> tuple[str, ...]:
    """The result's warnings, less the engine's warning that the sides' sources differ
    when the header's `clause` names both (`sources_clause`): the one that opens with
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


def dropped_line_covers(exclusion: Exclusion, *, zero_counted: bool) -> bool:
    """Whether a `share_of`, `quotient_of` or `join` digest's own left-out sentences
    cover `exclusion`, so the exclusion sentences leave it out: an `unmatched_key`
    record, which the dropped-keys sentence counts, and, when the digest counts the
    cells with a zero denominator (`zero_counted`), every `zero_denominator` record."""
    return exclusion.reason == "unmatched_key" or (
        zero_counted and exclusion.reason == "zero_denominator"
    )


def named[T](
    items: Sequence[T], text: Callable[[T], str] = str, *, total: int | None = None
) -> str | None:
    """Every one of `items`, each as its `text`, when there are at most `NAMED_CAP`;
    `None` when there are more, `total` when `items` is the head of a longer list, so
    the caller counts them. Only the items named are rendered, so a digest's cells
    (`digest_cells`) are those it shows."""
    count = len(items) if total is None else total
    if count > NAMED_CAP or count > len(items):
        return None
    return listed([text(item) for item in items])


def periods_left_out_lines(result: QuotientOfFacts | ShareOfFacts) -> list[str]:
    """A sentence for the periods one side reports and the other reports under no key,
    and one for the (key, period) pairs one side alone reports under a key that has
    rows, when there are any."""
    words = two_input_words(result)
    sides = (
        (words.part, result.numerator_unmatched_periods, result.numerator_only_periods),
        (words.whole, result.denominator_unmatched_periods, result.denominator_only_periods),
    )
    lines = []
    for side, periods, pairs in sides:
        if periods.count:
            nouns = period_nouns(periods.shown)
            text = named(periods.shown, total=periods.count) or counted(periods.count, nouns)
            lines.append(f"Only the {side} has data for {text}, so no figure is given there.")
        if pairs.count:
            text = (
                listed([pair_text(pair) for pair in pairs.shown])
                if pairs.count <= NAMED_CAP and pairs.complete
                else counted(pairs.count, words.keys)
            )
            lines.append(f"Only the {side} has data for {text}, so no figure is given there.")
    return lines


def pair_text(pair: OneSidedPair) -> str:
    """A key and the periods one side alone reports under it: the first and the last,
    or the one alone."""
    return f"{key_text(pair.key)} in {span_text(pair.first, pair.last)}"


def coverage_line(result: QuotientOfFacts | ShareOfFacts) -> str | None:
    """The periods both sides report, when either side reports fewer than it offers;
    `None` when both cover every period they offer."""
    if result.numerator_coverage_fraction >= 1 and result.denominator_coverage_fraction >= 1:
        return None
    words = two_input_words(result)
    both, part, whole = (
        period_range_text(periods)
        for periods in (
            result.matched_periods,
            result.numerator_periods,
            result.denominator_periods,
        )
    )
    # Ranges that read alike say nothing; the one-sided period sentences name the gaps.
    if both == part == whole:
        return None
    return f"Both have data for {both}; the {words.part} has {part} and the {words.whole} {whole}."


@dataclass(frozen=True)
class TwoInputWords:
    """What a two-input verb calls its sides and its keys: a share's part and whole, a
    quotient's numerator and denominator."""

    part: str
    whole: str
    keys: tuple[str, str]


_SHARE_WORDS = TwoInputWords(part="part", whole="whole", keys=("member", "members"))
_QUOTIENT_WORDS = TwoInputWords(part="numerator", whole="denominator", keys=("key", "keys"))


def two_input_words(result: QuotientOfFacts | ShareOfFacts) -> TwoInputWords:
    """The words `result`'s verb reads its sides in."""
    return _SHARE_WORDS if isinstance(result, ShareOfFacts) else _QUOTIENT_WORDS


def dropped_keys_lines(
    result: QuotientOfFacts | ShareOfFacts, *, zero_whole: Bounded[KeyPairs] | None = None
) -> list[str]:
    """A sentence per kind of key the result holds no row for, naming the keys when
    there are at most `NAMED_CAP`: with no matching whole, sharing no period with it,
    and, for a quotient, `zero_whole`, with a zero denominator in every period."""
    words = two_input_words(result)
    dropped = [
        (f"with no matching {words.whole}", result.unmatched_keys),
        (f"sharing no period with the {words.whole}", result.keys_without_shared_period),
    ]
    if zero_whole is not None:
        dropped.append((f"with a zero {words.whole} in every period", zero_whole))
    lines = []
    for why, keys in dropped:
        if not keys.count:
            continue
        text = named(keys.shown, key_text, total=keys.count) or counted(keys.count, words.keys)
        lines.append(f"Left out, {why}: {text}.")
    return lines


def percent_unit() -> UnitReading:
    """The unit a share prints in."""
    return unit_reading(PERCENT_UNIT)


def printed_values(values: Sequence[float], *, unit: UnitReading) -> dict[float, Printed]:
    """Each of `values` printed once through the printing layer, keyed by the value, for
    a digest that derives figures, such as a share or a total, from the printed ones."""
    return {value: printed_figure(value, unit=unit) for value in values}


def printed(values: Sequence[float], *, unit: UnitReading) -> dict[float, str]:
    """Each of `values` as text, printed together as one set of operands
    (`printed_operands`), keyed by the value: a list read side by side, whose values
    within ten times of the largest share its precision."""
    unique = list(dict.fromkeys(values))
    shown = printed_operands(unique, unit=unit).operands
    return {value: figure.text for value, figure in zip(unique, shown, strict=True)}


def ordinal_text(value: float) -> str:
    """`12th`, `1st`, `22nd`: a rank position as an ordinal."""
    number = int(value)
    suffix = (
        "th"
        if 10 <= number % 100 <= 20
        else {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")  # codespell:ignore
    )
    return f"{number}{suffix}"
