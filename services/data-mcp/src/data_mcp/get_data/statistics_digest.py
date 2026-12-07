"""The get_data digest, with its statistics block: `render_get_data_digest`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from common.apis.composite import manifest_components
from common.materialisation.frame_ref import FrameRef
from common.reading.breakdown_labels import NO_LABELS, CellLabels
from common.reading.period_note import period_note
from common.reading.price_basis import price_basis_reading
from dfo_frame_grammar import FrameError
from dfo_frame_grammar.grammar import unit_request_from_json

from data_mcp.frames.register import MaterialisationOutcome
from data_mcp.frames.series_statistics import continued_series, continuing_method
from data_mcp.get_data.digest import (
    DEGRADED_FRAME_NOTE,
    DEPLOYMENT_CONSTANT_RE,
    DEPLOYMENT_CURRENT_REFS,
    SDG_PRICE_BASIS_RE,
    STAT_VARS_SUMMED,
    STATISTICS_SERIES_CAP,
    acknowledgement_line,
    breakdown_line,
    budget_warnings,
    citation_line,
    components_lines,
    coverage_line,
    description_lines,
    dropped_role_line,
    family_name,
    frame_reference_line,
    left_out_totals_lines,
    manifest_held_lines,
    operation_poll_line,
    price_basis_with_magnitude,
    remint_persist_failed_line,
    split_coverage_warnings,
    warning_lines,
)
from data_mcp.get_data.manifest import Manifest, SeriesStatisticsModel, party_totals_left_out
from data_mcp.upstream.version_description import VersionDescription

if TYPE_CHECKING:
    from data_mcp.get_data.digest import BreakdownLevel, OperationPollNote, SummedFamily


def render_get_data_digest(
    *,
    manifest: Manifest,
    frame_ref: FrameRef,
    entity_labels: Mapping[str, str],
    dropped_roles: Sequence[str],
    remint_persist_failed: bool = False,
    degraded_frame: MaterialisationOutcome | None = None,
    series_stats: Sequence[SeriesStatisticsModel] | None = None,
    statistics_fetch_failed: bool = False,
    operation_poll: OperationPollNote | None = None,
    breakdown: BreakdownLevel | None = None,
    description: VersionDescription | None = None,
    summed: SummedFamily | None = None,
    cell_labels: CellLabels = NO_LABELS,
) -> str:
    """Render `manifest` into the model-facing digest for `get_data`.

    Args:
        manifest: The stripped mint-route manifest this call retrieved.
        frame_ref: The reference the frame is held under
            (`common.materialisation.frame_name.frame_ref_for`).
        entity_labels: dcid -> name, for every entity this call's own
            resolution named. A dcid outside this map (e.g. one carried over
            unchanged from the base definition, which this call never
            resolved) renders as itself.
        dropped_roles: Roles the base definition bound that an incoming,
            non-empty `entities` override silently left unbound.
        remint_persist_failed: This call re-minted under a new `spec_id` and
            could not confirm the definition store write -- the store was
            unreachable, or the write outran the deadline and may still land.
            The frame reference below is genuine and usable right now, but a
            later `get_data` call passing that same `spec_id` may not find it
            registered.
        degraded_frame: The `"degraded"` outcome of this call's
            `data_mcp.frames.register.materialise_and_register`: the mint
            succeeded and the frame reference below names its result, but the frame is not
            confirmed held. A `"fetch"` or `"store_unchecked"` outcome read no rows,
            so its note says the columns are unconfirmed. A `"store_write"` outcome
            read the frame and renders no note, as does `None` (the default).
        series_stats: The rows `data_mcp.frames.series_statistics.fetch_series_statistics`
            read off `manifest`'s own statistics artifact, already fetched
            by the caller -- this function does no I/O of its own. Only
            meaningful, and only ever read, when
            `statistics_needs_fetch(manifest.series_count)` was true;
            ignored otherwise, since a count of `0`, past the cap, or `None`
            renders from `manifest.series_count` alone.
        statistics_fetch_failed: The caller tried the fetch
            `statistics_needs_fetch` called for and it raised -- an artifact
            fetch or a Parquet decode failure. Renders a count-only line with
            a note rather than raising: the mint itself succeeded and the
            frame reference above is real, so a sidecar-artifact hiccup
            degrades this section alone, exactly like a degraded frame fetch
            degrades the frame reference's own section.
        operation_poll: Set when this call's own mint crossed apis' sync
            budget and was queued as an operation, then polled to completion
            here before returning. `None` (the default) renders no note,
            which is every call's outcome except this one -- an ordinary
            synchronous mint never touches `data_mcp.upstream.operations` at all.
        breakdown: Set when this call summed the family within each code of one
            code system at one hierarchy level. Renders a line after the
            coverage that names the frame's `stat_var` and
            `stat_var_<code_system>` columns.
        description: apis' description of the manifest's version
            (`data_mcp.upstream.version_description.fetch_version_description`), the one
            the version's cards carry. Its citation, which names the sources, and its
            latest period replace the manifest's citation line, and its steps, caveats and gaps
            follow as one line each. `None` (the read failed, or the default)
            renders the manifest's citation line alone.
        summed: The family the frame summed (`summed_family`), `None` (the default) for
            a frame that summed none.
        cell_labels: The labels of the cells the series statistics name: breakdown
            cells (`stat_var_<axis>` entities) and place and party cells
            (`common.reading.breakdown_labels`). A cell without one is named by its value.

    Returns:
        A short prose digest: an acknowledgement of what was retrieved, its
        coverage, the components of a composite frame (`trace.components`), the group totals apis left out of the frame
        (`trace.party_totals_left_out`), any warnings that qualify that coverage, the period note
        of a one-year frame (`common.reading.period_note.period_note`), the partial and
        projected years the frame holds or left out
        (`data_mcp.get_data.digest.manifest_held_lines`), the frame
        reference for downstream tools, then the citation, per-series statistics, any
        dropped-role, remint-persistence, or operation-poll
        notes, any degraded-fetch note, the `stat_vars_summed` warning, and
        any remaining manifest warnings. On a summed version the acknowledgement
        names the family and the grain it was summed to, and each summed series is
        headed as the family's total.
    """
    definition = manifest.definition
    family = None if summed is None else family_name(summed, manifest.citation)
    # A stored version's `stat_vars_summed` warning only renders its message here;
    # whether the frame summed comes from `summed`.
    summed_warnings = [w for w in manifest.warnings if w.code == STAT_VARS_SUMMED]
    coverage_warnings, other_warnings = split_coverage_warnings(
        [w for w in manifest.warnings if w.code != STAT_VARS_SUMMED]
    )
    shown_coverage, shown_other, warning_remainder = budget_warnings(
        coverage_warnings, other_warnings
    )
    sections = [
        acknowledgement_line(
            definition, manifest.coverage, entity_labels, family=family, breakdown=breakdown
        ),
        coverage_line(manifest.coverage, definition),
    ]
    sections.extend(components_lines(manifest_components(manifest.trace)))
    if breakdown is not None:
        sections.append(breakdown_line(breakdown, spec_id=definition.spec_id))
    sections.extend(left_out_totals_lines(party_totals_left_out(manifest.trace), entity_labels))
    sections.extend(warning_lines(shown_coverage))
    if note := period_note(manifest.coverage.model_dump(mode="json")):
        sections.append(note)
    sections.extend(manifest_held_lines(manifest))
    sections.append(frame_reference_line(frame_ref))
    if description is not None:
        sections.extend(description_lines(description))
    elif manifest.citation.text or manifest.citation.sources:
        sections.append(citation_line(manifest.citation))
    sections.extend(
        _statistics_sections(
            manifest,
            series_stats,
            fetch_failed=statistics_fetch_failed,
            summed_ref=None if summed is None else summed.ref,
            family=family,
            breakdown=breakdown,
            cell_labels=cell_labels,
        )
    )
    sections.extend(dropped_role_line(role) for role in dropped_roles)
    if remint_persist_failed:
        sections.append(remint_persist_failed_line())
    if operation_poll is not None:
        sections.append(operation_poll_line(operation_poll))
    if degraded_frame is not None and degraded_frame.degraded_reason != "store_write":
        sections.append(DEGRADED_FRAME_NOTE)
    sections.extend(warning_lines(summed_warnings))
    sections.extend(warning_lines(shown_other))
    if warning_remainder > 0:
        sections.append(f"{warning_remainder} more warning(s) not shown.")
    return "\n\n".join(sections)


def _statistics_sections(
    manifest: Manifest,
    series_stats: Sequence[SeriesStatisticsModel] | None,
    *,
    fetch_failed: bool,
    summed_ref: str | None,
    family: str | None,
    breakdown: BreakdownLevel | None,
    cell_labels: CellLabels,
) -> list[str]:
    """One rendered block per series, or a single count-only line, or nothing.

    A series the mint's estimates continue (`continuing_method`) holds two
    rows, one per method, and renders as one block, its reported row's
    figures followed by a line naming the estimates' years
    (`continued_series`).

    `manifest.series_count` is `None` for a manifest minted before the field existed
    -- that snapshot renders everything else and simply carries no
    statistics section, the same as `0` (a mint that resolved to no series
    at all): neither is worth a line. Past `data_mcp.get_data.digest.STATISTICS_SERIES_CAP`, or on a
    fetch failure the caller already tried and reports via `fetch_failed`,
    only the count is rendered -- `series_stats` is never read in either
    case. Otherwise `series_stats` is exactly what the caller fetched from
    the manifest's own statistics artifact; series membership comes from
    those rows alone, never from `coverage.dimensions` or any other reading
    of the frame's own rows. `summed_ref` is the `stat_var` of a summed
    family's series and `family` its name (`data_mcp.get_data.digest.family_name`), both `None` for
    a
    frame that summed none. On a `breakdown` mint each row holds the family summed
    within one code, which the row's `stat_var_<code_system>` entity names.
    """
    series_count = manifest.series_count
    if not series_count:
        return []
    if series_count > STATISTICS_SERIES_CAP:
        return [
            f"Statistics: {series_count} series retrieved -- too many to "
            f"summarise individually (cap is {STATISTICS_SERIES_CAP})."
        ]
    if fetch_failed:
        return [
            f"Statistics: {series_count} series retrieved -- could not fetch or decode "
            "the statistics artifact, showing the count only."
        ]
    return [
        _series_statistics_block(
            series.reported,
            family if series.reported.stat_var == summed_ref else None,
            estimates=series.estimates,
            breakdown=breakdown,
            cell_labels=cell_labels,
        )
        for series in continued_series(series_stats or (), continuing=continuing_method(manifest))
    ]


def _series_statistics_block(
    series: SeriesStatisticsModel,
    family: str | None,
    *,
    estimates: SeriesStatisticsModel | None = None,
    breakdown: BreakdownLevel | None = None,
    cell_labels: CellLabels = NO_LABELS,
) -> str:
    """One series' block, headed as the summed total of `family` when it is one, or
    on a `breakdown` as `family` summed within the code its `stat_var_<code_system>`
    entity names, with a line for the `estimates` continuing it past its reported end.
    Each entity is named by its label in `cell_labels`, else by its ref."""
    code_column = None if breakdown is None else f"stat_var_{breakdown.code_system}"
    code = next(
        (
            cell_labels.text(entity.role, entity.ref)
            for entity in series.entities
            if entity.role == code_column
        ),
        None,
    )
    if family is None:
        header = series.stat_var
    elif breakdown is not None and code is not None:
        header = f"Sum of {family} within {breakdown.code_system} code {code}"
    else:
        header = f"Summed total of {family}"
    header_pieces = [header]
    header_pieces.extend(
        f"{entity.role} {cell_labels.text(entity.role, entity.ref)}"
        for entity in series.entities
        if family is None or entity.role != code_column
    )
    unit = series.facet.get("unit")
    if isinstance(unit, str):
        reading = _unit_reading(unit)
        header_pieces.append(f"unit {unit} ({reading})" if reading else f"unit {unit}")
    elif isinstance(unit, Mapping) and (converted := _converted_reading(unit)) is not None:
        header_pieces.append(f"unit converted to {converted}")
    first = f"first {_format_magnitude(series.first.value)} ({series.first.period})"
    latest = f"latest {_format_magnitude(series.latest.value)} ({series.latest.period})"
    minimum = f"min {_format_magnitude(series.minimum.value)} ({series.minimum.period})"
    maximum = f"max {_format_magnitude(series.maximum.value)} ({series.maximum.period})"
    lines = [
        " · ".join(header_pieces),
        f"  {first} · {latest} · {minimum} · {maximum}",
    ]
    if series.change is not None:
        change_line = f"  change over window {_format_magnitude(series.change.absolute)}"
        if series.change.percent is not None:
            change_line += f" ({_format_percent(series.change.percent)}%)"
        lines.append(change_line)
    if estimates is not None:
        method = estimates.facet.get("measurementMethod")
        lines.append(
            f"  continued {estimates.first.period} to {estimates.latest.period} by its "
            f"source's {method} values, part of this one series: "
            f"first {_format_magnitude(estimates.first.value)} ({estimates.first.period}) · "
            f"latest {_format_magnitude(estimates.latest.value)} ({estimates.latest.period})"
        )
    return "\n".join(lines)


def _format_magnitude(value: float) -> str:
    """Scale a statistic value to a short magnitude string, e.g. `12.4m`, `-2.6m`.

    Always scaled to thousand/million/billion at one decimal place, so a
    statistic (a citable figure the materialisation library computed) never
    reads back as a literal observation value.
    """
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    if magnitude >= 1_000_000_000:
        return f"{sign}{magnitude / 1_000_000_000:.1f}b"
    if magnitude >= 1_000_000:
        return f"{sign}{magnitude / 1_000_000:.1f}m"
    if magnitude >= 1_000:
        return f"{sign}{magnitude / 1_000:.1f}k"
    return f"{sign}{magnitude:.1f}"


def _format_percent(value: float) -> str:
    return f"{value:.0f}"


def _unit_reading(unit: str) -> str | None:
    """A plain-language current-vs-constant-prices reading of a recognised unit code.

    Matches only the SDG/OECD price-basis form and this deployment's own
    current- and constant-price refs. Every other code, recognised elsewhere
    or not, has no reading here and renders as itself.
    """
    match = SDG_PRICE_BASIS_RE.match(unit)
    if match:
        return price_basis_with_magnitude(
            current=match.group(1) == "CU",
            year=match.group(2),
            currency=match.group("currency"),
            magnitude=match.group("magnitude"),
        )
    if unit in DEPLOYMENT_CURRENT_REFS:
        return price_basis_with_magnitude(current=True, year=None, currency=unit, magnitude=None)
    match = DEPLOYMENT_CONSTANT_RE.match(unit)
    if match:
        return price_basis_with_magnitude(
            current=False,
            year=match.group("year"),
            currency=match.group("currency"),
            magnitude=None,
        )
    return None


def _converted_reading(unit: Mapping[str, object]) -> str | None:
    """A converted unit's price basis in words, with whose prices deflated it, such as
    "constant 2024 prices, US dollars, donor prices". `None` for an object outside
    the frame grammar's unit request."""
    try:
        request = unit_request_from_json(unit)
    except FrameError:
        return None
    return price_basis_reading(
        currency=request.currency,
        prices=request.prices,
        base_year=request.base_year,
        deflation_basis=request.deflation_basis,
    )
