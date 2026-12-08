"""The get_data digest, with its series lines: `compose_get_data_digest`, and its text
alone, `render_get_data_digest`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from common.apis.composite import manifest_components
from common.apis.dcid import ENTITY_DCID_MARKER
from common.mcp.warning_audience import for_model
from common.reading.breakdown_labels import BREAKDOWN_COLUMN_PREFIX, NO_LABELS, CellLabels
from common.reading.figures import (
    SeriesPoint,
    UnitInput,
    UnitReading,
    printed,
    printed_operands,
    series_summary,
    unit_reading,
)
from common.reading.period_note import period_note

from data_mcp.frames.register import MaterialisationOutcome
from data_mcp.frames.series_statistics import ContinuedSeries, continued_series, continuing_method
from data_mcp.get_data.digest import (
    DEGRADED_FRAME_NOTE,
    STAT_VARS_SUMMED,
    STATISTICS_SERIES_CAP,
    breakdown_line,
    budgeted_notes,
    citation_line,
    components_lines,
    description_lines,
    dropped_role_line,
    family_name,
    frame_measures,
    group_totals_lines,
    held_line,
    lead_line,
    left_out_totals_lines,
    member_nouns,
    preposition_of,
    remint_persist_failed_line,
    source_key,
    split_coverage_warnings,
    split_line,
)
from data_mcp.get_data.manifest import (
    CoverageModel,
    Manifest,
    SeriesStatisticsModel,
    party_totals_left_out,
)
from data_mcp.upstream.version_description import VersionDescription

if TYPE_CHECKING:
    from data_mcp.get_data.digest import BreakdownLevel, SummedFamily

# What the digest says when the figures of a frame within the cap could not be read.
STATISTICS_UNFETCHED = (
    "The figures could not be fetched this time. Call get_data again with the same arguments."
)


@dataclass(frozen=True, slots=True)
class GetDataDigest:
    """A get_data digest and where its list lines sit.

    Attributes:
        text: The digest a model reads.
        list_lines: The series lines and their estimates sentences, as `[start, end)`
            pairs of 0-based indices into `text.splitlines()`
            (`common.mcp.meta_keys.DIGEST_LIST_LINES_META_KEY`). Empty when the digest
            lists no series.
    """

    text: str
    list_lines: tuple[tuple[int, int], ...]


def compose_get_data_digest(
    *,
    manifest: Manifest,
    entity_labels: Mapping[str, str],
    dropped_roles: Sequence[str],
    remint_persist_failed: bool = False,
    degraded_frame: MaterialisationOutcome | None = None,
    series_stats: Sequence[SeriesStatisticsModel] | None = None,
    statistics_fetch_failed: bool = False,
    breakdown: BreakdownLevel | None = None,
    description: VersionDescription | None = None,
    summed: SummedFamily | None = None,
    cell_labels: CellLabels = NO_LABELS,
) -> GetDataDigest:
    """Render `manifest` into the model-facing digest for `get_data`, with the lines
    of its series section marked as list lines.

    Args:
        manifest: The stripped mint-route manifest this call retrieved.
        entity_labels: ref -> name for the places, parties and StatVars this call
            labelled: the identity's entities, the group totals apis left out of the
            frame, the series' StatVars and the refs its warnings name. A ref outside
            this map renders as itself.
        dropped_roles: Roles the base definition bound that an incoming,
            non-empty `entities` override silently left unbound.
        remint_persist_failed: This call re-minted under a new `spec_id` and
            could not confirm the definition store write. The frame reference is
            usable now, but a later `get_data` call passing that same `spec_id` may not
            find it registered.
        degraded_frame: The `"degraded"` outcome of this call's
            `data_mcp.frames.register.materialise_and_register`. A `"fetch"` or
            `"store_unchecked"` outcome read no rows, so its note says the columns are
            unconfirmed. A `"store_write"` outcome read the frame and renders no note,
            as does `None` (the default).
        series_stats: The rows `data_mcp.frames.series_statistics.fetch_series_statistics`
            read off `manifest`'s own statistics artifact, already fetched by the
            caller. Read only when `statistics_needs_fetch(manifest.series_count)` was
            true.
        statistics_fetch_failed: The caller tried the fetch `statistics_needs_fetch`
            called for and it failed. The digest says so in place of the series lines.
        breakdown: Set when this call summed the family within each code of one
            code system at one hierarchy level. Renders a line after the lead naming
            the `stat_var_<code_system>` column a step filters on to pick codes.
        description: apis' description of the manifest's version
            (`data_mcp.upstream.version_description.fetch_version_description`). Its
            title and `about` block name the data in the lead, and its citation and
            caveats follow the series. `None` renders the manifest's citation line.
        summed: The family the frame summed (`summed_family`), `None` (the default) for
            a frame that summed none.
        cell_labels: The labels of the cells the series statistics name: breakdown
            cells and place and party cells (`common.reading.breakdown_labels`). A cell
            without one is named by its value.

    Returns:
        The lead line naming the data and what it covers (`lead_line`), the group
        totals a role holds beside its parties, the components of a composite frame,
        the group totals apis left out of the frame, any warnings that qualify the
        coverage, the period note of a one-year frame, the series lines or what a frame
        too wide to list is split by, the source and caveats, the partial and projected
        years worth stating (`held_line`), any dropped-role, remint or degraded-fetch
        notes, and the remaining warnings a model reads (`common.mcp.warning_audience`).
        The warnings and caveats print in full within the budgets `budgeted_notes`
        keeps, and a last line counts the rest by kind. `list_lines` spans the series
        section.
    """
    family = None if summed is None else family_name(summed, manifest.citation)
    # Only the warnings a model reads render (`for_model`).
    shown_warnings = for_model(manifest.warnings)
    # A stored version's `stat_vars_summed` warning only renders its message here;
    # whether the frame summed comes from `summed`.
    coverage_warnings, other_warnings = split_coverage_warnings(
        [w for w in shown_warnings if w.code != STAT_VARS_SUMMED]
    )
    # Which warnings and caveats print in full is settled here, before any section is
    # built, so their number and length never decide whether the result fits.
    notes = budgeted_notes(
        coverage=coverage_warnings,
        caveats=[] if description is None else [c.text for c in description.caveats],
        summed=[w for w in shown_warnings if w.code == STAT_VARS_SUMMED],
        other=other_warnings,
    )
    listed = _listed_series(manifest, series_stats, fetch_failed=statistics_fetch_failed)
    readings = [_reading(series.reported, description) for series in listed]
    sections = [
        lead_line(
            manifest,
            labels=entity_labels,
            description=description,
            unit=_shared_unit(readings, description),
            family=family,
            family_titled=summed is not None and summed.label is not None,
            breakdown=breakdown,
        )
    ]
    sections.extend(group_totals_lines(manifest.coverage, description=description))
    sections.extend(components_lines(manifest_components(manifest.trace)))
    if breakdown is not None:
        sections.append(breakdown_line(breakdown, description=description))
    sections.extend(
        left_out_totals_lines(
            party_totals_left_out(manifest.trace),
            entity_labels,
            coverage=manifest.coverage,
            source_names=_source_names(manifest, description),
            cited=[source.ref for source in manifest.citation.sources],
        )
    )
    sections.extend(notes.coverage)
    if note := period_note(manifest.coverage.model_dump(mode="json")):
        sections.append(note)
    series_at: int | None = None
    if listed:
        series_at = len(sections)
        sections.append(
            _series_lines(
                listed,
                readings,
                coverage=manifest.coverage,
                labels=entity_labels,
                summed_ref=None if summed is None else summed.ref,
                family=family,
                cell_labels=cell_labels,
            )
        )
    elif statistics_fetch_failed and _within_cap(manifest.series_count):
        sections.append(STATISTICS_UNFETCHED)
    elif manifest.series_count and manifest.series_count > STATISTICS_SERIES_CAP:
        split = split_line(
            manifest.coverage,
            description=description,
            series_count=manifest.series_count,
            measures=frame_measures(manifest.trace),
            summed=summed is not None,
            breakdown=breakdown,
        )
        if split is not None:
            sections.append(split)
    if description is not None:
        sections.extend(description_lines(description, caveats=notes.caveats))
    elif manifest.citation.text or manifest.citation.sources:
        sections.append(citation_line(manifest.citation))
    if held := held_line(manifest):
        sections.append(held)
    sections.extend(dropped_role_line(role, coverage=manifest.coverage) for role in dropped_roles)
    if remint_persist_failed:
        sections.append(remint_persist_failed_line())
    if degraded_frame is not None and degraded_frame.degraded_reason != "store_write":
        sections.append(DEGRADED_FRAME_NOTE)
    sections.extend(notes.summed)
    sections.extend(notes.other)
    if notes.rest is not None:
        sections.append(notes.rest)
    return GetDataDigest(
        text=_SECTION_BREAK.join(sections),
        list_lines=() if series_at is None else (_line_span(sections, series_at),),
    )


# What separates two sections of the digest.
_SECTION_BREAK = "\n\n"


def _line_span(sections: Sequence[str], index: int) -> tuple[int, int]:
    """The `[start, end)` lines of `sections[index]` in the sections joined by
    `_SECTION_BREAK`, counted as `str.splitlines` counts them."""
    before = "".join(section + _SECTION_BREAK for section in sections[:index])
    start = len(before.splitlines())
    return start, start + len(sections[index].splitlines())


def render_get_data_digest(
    *,
    manifest: Manifest,
    entity_labels: Mapping[str, str],
    dropped_roles: Sequence[str],
    remint_persist_failed: bool = False,
    degraded_frame: MaterialisationOutcome | None = None,
    series_stats: Sequence[SeriesStatisticsModel] | None = None,
    statistics_fetch_failed: bool = False,
    breakdown: BreakdownLevel | None = None,
    description: VersionDescription | None = None,
    summed: SummedFamily | None = None,
    cell_labels: CellLabels = NO_LABELS,
) -> str:
    """The text of the digest `compose_get_data_digest` renders from the same
    arguments, for a reader with no use for where its list lines sit."""
    return compose_get_data_digest(
        manifest=manifest,
        entity_labels=entity_labels,
        dropped_roles=dropped_roles,
        remint_persist_failed=remint_persist_failed,
        degraded_frame=degraded_frame,
        series_stats=series_stats,
        statistics_fetch_failed=statistics_fetch_failed,
        breakdown=breakdown,
        description=description,
        summed=summed,
        cell_labels=cell_labels,
    ).text


def _source_names(manifest: Manifest, description: VersionDescription | None) -> dict[str, str]:
    """Each cited source's name by `source_key`: the manifest citation's labels, then the
    description's, which the Source line prints when there is a description."""
    # apis labels a source it has no name for by its dcid, which names nothing.
    names = {
        source_key(source.ref): source.label
        for source in manifest.citation.sources
        if source.label != source.ref
    }
    for source in description.sources if description is not None else ():
        if source.ref and source.label != source.ref:
            names[source_key(source.ref)] = source.label
    return names


def summarised(
    manifest: Manifest,
    series_stats: Sequence[SeriesStatisticsModel] | None,
    *,
    fetch_failed: bool,
) -> bool:
    """Whether the digest states every series' first, latest, lowest and highest values
    and its change: the statistics were fetched for a frame within the cap."""
    return bool(_listed_series(manifest, series_stats, fetch_failed=fetch_failed))


def _within_cap(series_count: int | None) -> bool:
    return series_count is not None and 0 < series_count <= STATISTICS_SERIES_CAP


def _listed_series(
    manifest: Manifest,
    series_stats: Sequence[SeriesStatisticsModel] | None,
    *,
    fetch_failed: bool,
) -> list[ContinuedSeries]:
    """The series the digest lists one line each: every series of a frame within the
    cap whose statistics were fetched, a series its estimates continue counted once
    (`continued_series`). Empty for a frame past the cap, an old record with no count,
    or a failed fetch."""
    if fetch_failed or not _within_cap(manifest.series_count) or not series_stats:
        return []
    return list(continued_series(series_stats, continuing=continuing_method(manifest)))


def _reading(series: SeriesStatisticsModel, description: VersionDescription | None) -> UnitReading:
    """How `series`' unit reads: its facet's unit, labelled by the description's unit
    when the two name the same ref, else the description's unit when the facet names
    none and the description names one ref. A `{ref, label}` facet reads as its ref with that label."""
    unit: UnitInput = series.facet.get("unit")
    if isinstance(unit, Mapping) and isinstance(ref := unit.get("ref"), str):
        label = unit.get("label")
        return unit_reading(ref, label=label if isinstance(label, str) else None)
    stated = description.about.unit if description is not None else None
    if stated is None or stated.ref is None:
        # A quotient's unit has no ref of its own to read.
        return unit_reading(unit)
    if unit is None:
        return unit_reading(stated.ref, label=stated.label)
    same = isinstance(unit, str) and unit.removeprefix("dcid:") == stated.ref.removeprefix("dcid:")
    return unit_reading(unit, label=stated.label if same else None)


def _shared_unit(
    readings: Sequence[UnitReading], description: VersionDescription | None
) -> str | None:
    """The unit label every listed series shares, else the description's unit, else
    `None`."""
    labels = {reading.label for reading in readings}
    if readings and len(labels) == 1:
        return labels.pop() or None
    if not readings and description is not None and description.about.unit is not None:
        return description.about.unit.label or None
    return None


def _series_lines(
    listed: Sequence[ContinuedSeries],
    readings: Sequence[UnitReading],
    *,
    coverage: CoverageModel,
    labels: Mapping[str, str],
    summed_ref: str | None,
    family: str | None,
    cell_labels: CellLabels,
) -> str:
    """One line per series through `common.reading.figures.series_summary`, headed by
    what tells it apart from the others: its value of each role whose values differ
    (`_role_header`), the StatVar when several are listed, the unit when units differ,
    and any other facet value that differs. A lone series has no header and starts
    "First"."""
    reported = [series.reported for series in listed]
    varying = _varying_roles(reported)
    several_stat_vars = len({series.stat_var for series in reported}) > 1
    several_units = len({reading.label for reading in readings}) > 1
    facets = _varying_facets(reported)
    lines = []
    for series, reading in zip(listed, readings, strict=True):
        row = series.reported
        refs = {entity.role: entity.ref for entity in row.entities}
        header = [
            _role_header(role, refs.get(role), coverage, labels=labels, cell_labels=cell_labels)
            for role in varying
        ]
        if several_stat_vars:
            header.insert(0, _stat_var_name(row.stat_var, labels, summed_ref, family))
        if several_units and reading.label:
            header.append(reading.label)
        header.extend(str(row.facet[key]) for key in facets if row.facet.get(key) is not None)
        line = _summary(row, reading, label=", ".join(header) if len(listed) > 1 else None)
        if series.estimates is not None:
            line += "\n" + _estimates_sentence(series.estimates, reading)
        lines.append(line)
    return "\n".join(lines)


def _cell_name(role: str, ref: str, *, labels: Mapping[str, str], cell_labels: CellLabels) -> str:
    """A series' value of `role` by its label, found under the ref with or without its
    `dcid:` marker. A breakdown code (`stat_var_<axis>`) keeps its value beside its
    label, since a filter on the column names the value."""
    if role.startswith(BREAKDOWN_COLUMN_PREFIX):
        return cell_labels.text(role, ref)
    bare = ref.removeprefix(ENTITY_DCID_MARKER)
    return (
        cell_labels.label(role, ref)
        or labels.get(ref)
        or labels.get(bare)
        or labels.get(f"{ENTITY_DCID_MARKER}{bare}")
        or bare
    )


def _varying_facets(series: Sequence[SeriesStatisticsModel]) -> list[str]:
    """The facets other than the unit whose values differ across `series`, in the order
    the series first hold them."""
    keys = dict.fromkeys(key for row in series for key in row.facet if key != "unit")
    return [key for key in keys if len({repr(row.facet.get(key)) for row in series}) > 1]


def _varying_roles(series: Sequence[SeriesStatisticsModel]) -> list[str]:
    """The roles whose value differs across `series`, in the order the series first
    hold them. A series that holds no value of a role holds its absence, a value of
    its own, so two series that differ only in whether they state a role differ."""
    roles = list(dict.fromkeys(entity.role for row in series for entity in row.entities))
    values = [{entity.role: entity.ref for entity in row.entities} for row in series]
    return [role for role in roles if len({refs.get(role) for refs in values}) > 1]


def _role_header(
    role: str,
    ref: str | None,
    coverage: CoverageModel,
    *,
    labels: Mapping[str, str],
    cell_labels: CellLabels,
) -> str:
    """A series' value of `role` in its header: the member's name (`_cell_name`), after
    "from" or "to" on a flow axis (`preposition_of`) so a flow keeps its direction, or
    "no provider stated", by the role's noun (`member_nouns`), when the series holds
    none."""
    if ref is None:
        return f"no {member_nouns(coverage, role)[0]} stated"
    name = _cell_name(role, ref, labels=labels, cell_labels=cell_labels)
    preposition = preposition_of(coverage, role)
    return name if preposition == "for" else f"{preposition} {name}"


def _stat_var_name(
    stat_var: str, labels: Mapping[str, str], summed_ref: str | None, family: str | None
) -> str:
    if stat_var == summed_ref and family is not None:
        return family
    return labels.get(stat_var) or stat_var.removeprefix("dcid:")


def _summary(series: SeriesStatisticsModel, unit: UnitReading, *, label: str | None) -> str:
    """One series as `series_summary` writes it; a series of one period states its one
    value."""
    if series.first.period == series.latest.period:
        head = f"{label}: " if label else ""
        return f"{head}{printed(series.first.value, unit=unit).text} ({series.first.period})"
    text = series_summary(
        first=SeriesPoint(series.first.period, series.first.value),
        latest=SeriesPoint(series.latest.period, series.latest.value),
        lowest=SeriesPoint(series.minimum.period, series.minimum.value),
        highest=SeriesPoint(series.maximum.period, series.maximum.value),
        unit=unit,
        label=label,
    )
    return text if label else text[:1].upper() + text[1:]


def _estimates_sentence(estimates: SeriesStatisticsModel, unit: UnitReading) -> str:
    """The sentence for the estimates continuing a series past its reported end."""
    first, latest = (
        shown.text
        for shown in printed_operands(
            [estimates.first.value, estimates.latest.value], unit=unit
        ).operands
    )
    method = estimates.facet.get("measurementMethod")
    return (
        f"Continued {estimates.first.period} to {estimates.latest.period} by the source's "
        f"{method} values: first {first} ({estimates.first.period}), latest {latest} "
        f"({estimates.latest.period})."
    )
