"""`SeriesEvidence`, `evidence_from_source` and the series checks."""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from typing import NamedTuple, cast

import pyarrow as pa
import pyarrow.compute as pc
from common.apis.dcid import bare_dcid, is_dcid
from common.reading.breakdown_labels import Cell
from data_mcp.frames.series_statistics import continuing_method, series_index
from data_mcp.get_data.manifest import Manifest
from dfo_frame_grammar.columnar import array_kernel, scalar_kernel, unit_codes
from dfo_frame_grammar.grammar import DEFLATION_BASES
from pydantic import JsonValue, ValidationError

from harness.pipeline.evidence.entities import RetrievalEvidence, StatedUnit, coverage_severity
from harness.pipeline.evidence.period_scope import asked_for, held_period
from harness.pipeline.evidence.source_checks import SERIES_CODES
from harness.pipeline.evidence.units import (
    UNREADABLE_UNIT_CHARS,
    UnitReading,
    describe_unit,
    read_unit,
    unit_wording,
)
from harness.plan.model.requirements import DatasetRequirement, Unit
from harness.plan.model.text import truncate
from harness.plan.terms.records import (
    EvidenceIssue,
    EvidenceIssueCode,
    Period,
    SeriesEntity,
    Severity,
    SpecId,
    StrictModel,
)
from harness.plan.terms.workflow import ResolvedEntity, SelectedSource

logger = logging.getLogger(__name__)


class SeriesEvidence(StrictModel):
    """One series of a retrieved frame whose coverage `series_issues` reports on."""

    stat_var: str
    entities: tuple[SeriesEntity, ...]
    first_year: int
    latest_year: int
    observations: int
    magnitude: float


def evidence_from_source(source: SelectedSource) -> RetrievalEvidence:
    """The evidence a discovered source offers before anything is retrieved."""
    return RetrievalEvidence(
        origin="discovery",
        spec_id=source.spec_id,
        has_data=source.has_data,
        entities=source.entities,
        open_entity_axes=source.open_entity_axes,
        groups=source.groups,
        entity_refs=source.entity_refs,
        bound_refs=source.bound_refs,
        unit_ref=source.unit_ref,
        unit_label=source.unit_label,
        stated_unit=_stated(source_stated_unit(source)),
        provenance_ref=source.provenance_ref,
        provenance_label=source.provenance_label,
        resolved_sources=source.resolved_sources,
        window=source.coverage_window,
        identity=source.identity,
    )


def source_stated_unit(source: SelectedSource) -> Unit | None:
    """The whole unit `source` states it is served in: the unit in force its `/v2` part
    states (`SelectedSource.unit_in_force`), else the unit its definition binds by
    request (`requested_unit`). The definition is read only where the part leaves the
    unit unstated: a part with no other unit lists no unit option, a part whose served
    currency or price basis it does not state names none on its active one, and an entry
    a part offers states none. `None` where neither states a unit."""
    if source.unit_in_force is not None:
        return Unit.model_validate(source.unit_in_force.model_dump())
    return requested_unit(source.identity)


def _stated(unit: Unit | None) -> StatedUnit | None:
    """`unit` as a `StatedUnit` that names no deflation basis."""
    return None if unit is None else StatedUnit.model_validate(unit.model_dump())


def requested_unit(identity: Mapping[str, JsonValue] | None) -> Unit | None:
    """The unit a definition binds by request (`facets.unit.request`, or `unit` in an
    identity version 2 definition), which its frame is
    converted to on fetch.

    A request states a currency, a price basis and a base year. Whose prices
    deflate a constant-price conversion is a fact of the conversion, which the
    converted frame's unit cells state (`StatedUnit.deflation_basis`). `None`
    when the definition binds no unit by request, or binds one that is not a
    single `Unit`, such as a currency named by entity role, which resolves per
    row. An identity version 2 definition states it as its `unit`.
    """
    if (identity or {}).get("identity_version") == 2:
        request = (identity or {}).get("unit")
    else:
        facets = (identity or {}).get("facets")
        unit = facets.get("unit") if isinstance(facets, dict) else None
        request = unit.get("request") if isinstance(unit, dict) else None
    if not isinstance(request, dict):
        return None
    try:
        return Unit.model_validate(request)
    except ValidationError:
        return None


def evidence_from_manifest(
    manifest: Manifest, *, series_stats: pa.Table | None = None
) -> RetrievalEvidence:
    """The evidence a `get_data` manifest gives about what was retrieved.

    `series_stats` is the manifest's own statistics artifact, already fetched
    by the caller (`harness.pipeline.execution.run`, through
    `data_mcp.frames.series_statistics.fetch_series_statistics_table`) -- per-series figures live in
    a Parquet artifact rather than on the manifest, so this function does no I/O of
    its own and reads whatever the caller resolved. Entities and the unit come
    from it, the window from the earliest first and latest last period
    across it, each read over the columns and their distinct values rather
    than series by series; `None` (the manifest carries no statistics artifact
    and names no series count, an old record) or a table with no rows
    (`series_count == 0`) leaves those unknown, and the checks that read `series` treat both the same as
    unavailable, per `series_issues`. Provenance comes from
    `citation.sources`: one source's `ref`/`label`, several joined with
    `"; "`. `axis_by_column` comes from `coverage.dimensions`, each label with
    its flow axis. An empty identity is recorded as none held, so it compares as an
    approved source that held none does. `resolved_stat_vars` comes from
    `trace.resolved_stat_vars` -- upstream's own record of every StatVar the
    spec resolved to at mint time -- read separately from `series_stats`
    since a stat_var the spec resolved to but that carried no observations
    for the entities and years asked is still part of the binding, not
    absent from it.
    """
    read = _series_units(series_stats) if series_stats is not None else _SeriesUnits()
    _log_unreadable_units(manifest.definition.spec_id, read)
    # The manifest is the record of what was retrieved, so a unit that could not
    # be read leaves the unit unknown even beside readable ones.
    unit = next(iter(read.units)) if len(read.units) == 1 and not read.unreadable else None
    sources = manifest.citation.sources
    return RetrievalEvidence(
        origin="manifest",
        spec_id=manifest.definition.spec_id,
        has_data=manifest.coverage.rows > 0,
        stat_vars=_series_stat_vars(series_stats) if series_stats is not None else (),
        resolved_stat_vars=_resolved_stat_vars(manifest.trace),
        family_member_digest=_family_member_digest(manifest.trace),
        family_member_count=_family_member_count(manifest.trace),
        entities=_series_entities(series_stats) if series_stats is not None else (),
        axis_by_column={
            dimension.label: dimension.axis for dimension in manifest.coverage.dimensions
        },
        unit_ref=unit if isinstance(unit, str) else None,
        stated_unit=unit if isinstance(unit, StatedUnit) else None,
        unreadable_unit=(
            truncate(read.unreadable[0], UNREADABLE_UNIT_CHARS) if read.unreadable else None
        ),
        unit_disagreement=len(read.units) > 1,
        disagreeing_units=(
            tuple(sorted(unit_wording(one) for one in read.units))
            if len(read.units) > 1 or (read.units and read.unreadable)
            else ()
        ),
        mixed_deflation=read.mixed_deflation and unit is not None,
        provenance_ref="; ".join(one.ref for one in sources) or None,
        provenance_label="; ".join(one.label for one in sources) or None,
        window=_window_of(series_stats),
        rows=manifest.coverage.rows,
        series=None
        if series_stats is None
        else series_stats.append_column(
            "series", series_index(series_stats, continuing=continuing_method(manifest))
        ),
        identity=cast(dict[str, JsonValue], dict(manifest.definition.identity)) or None,
    )


def read_source_unit(source: SelectedSource) -> UnitReading:
    """What `source`'s own unit states, read as `check_evidence` reads it: by the
    unit id's structure, then by the unit's text for whatever that leaves unstated."""
    evidence = evidence_from_source(source)
    return read_unit(evidence, describe_unit(evidence))


def series_rank(finding: EvidenceIssue) -> tuple[bool, float, str, tuple[str, ...]]:
    """Where the series `finding` is about sorts among others, largest first.

    A series is as large as its largest absolute value in any period
    (`EvidenceIssue.magnitude`), so a series of net repayments, negative
    throughout, ranks by how far it reaches below zero, and a series that
    stops early keeps the size it reached before. Series of equal size, or
    of none stated, sort by StatVar and then by their entities' refs.
    """
    size = finding.magnitude
    refs = tuple(entity.ref for entity in finding.entities)
    return size is None, -(size or 0.0), finding.stat_var or "", refs


def unlabelled_series_cells(findings: Iterable[EvidenceIssue], *, limit: int) -> list[Cell]:
    """The `(role, dcid)` cells, at most `limit`, of the entities the series
    findings among `findings` name with no label, the largest series' first
    (`series_rank`).

    A ref is looked up only if the nodes route accepts it once its `dcid:`
    marker is stripped. A breakdown cell (`stat_var_crsPurpose`) holds the
    code's dcid (dfo-apis `datasets_api.decode`), and its role says which
    axis's code it names (`common.reading.breakdown_labels.code_label`).

    An answer names the largest series that fall short
    (`harness.graph.answer`), so a lookup bounded this way still labels the
    series it names.
    """
    cells: dict[Cell, None] = {}
    for finding in sorted(
        (one for one in findings if one.code in SERIES_CODES and one.entities), key=series_rank
    ):
        for entity in finding.entities:
            if len(cells) == limit:
                return list(cells)
            if entity.label is None and is_dcid(dcid := bare_dcid(entity.ref)):
                cells.setdefault((entity.role, dcid))
    return list(cells)


def with_series_labels(
    findings: Iterable[EvidenceIssue], labels: Mapping[Cell, str]
) -> list[EvidenceIssue]:
    """`findings` with each series entity that has no label labelled by its
    `(role, dcid)` cell in `labels` (`unlabelled_series_cells`)."""

    def labelled(entity: SeriesEntity) -> SeriesEntity:
        label = labels.get((entity.role, bare_dcid(entity.ref)))
        if entity.label is not None or label is None:
            return entity
        return entity.model_copy(update={"label": label})

    return [
        finding.model_copy(
            update={"entities": tuple(labelled(entity) for entity in finding.entities)}
        )
        if finding.code in SERIES_CODES
        else finding
        for finding in findings
    ]


def series_issues(
    requirement: DatasetRequirement,
    evidence: RetrievalEvidence,
    approved: SelectedSource | None = None,
) -> list[EvidenceIssue]:
    """Per-series coverage: the requirement's period, one observation per year.

    Each series is held to the period on its own, so one entity's reach
    cannot stand in for another's. The manifest exposes each series' first
    and last period and its count, so a count short of the span means years
    are missing without saying which; a count above it means a grain finer
    than annual, or a facet the series did not split on. Missing years take
    the severity the requirement's `coverage` asks for; missing statistics
    are mandatory metadata the manifest failed to carry, and a grain that is
    not annual is never what was asked for, so both are errors whatever it
    says. A period with an open end runs on to the newest year the retrieval
    holds (`held_period`), and a series covering the period as stated but
    stopping before that year is a `WARNING` whatever `coverage` says, since
    it meets the requirement.

    Reading a count above the span as a finer grain rests on one series
    covering one entity per role. `compute_series_statistics` in apis'
    `dfo-data-tools` groups frame rows by every column but time_period,
    value and status, so two entities of the same role land in separate
    entries and a single entry's count is one entity's observations. A
    producer that merged entities into one entry would present a whole
    population's observations as one series and refuse it here as a grain
    error, which is what a ranking over a definition's full population
    would look like.

    A `window_short` or `coverage_gaps` finding carries its series'
    entities (`EvidenceIssue.entities`), each with the label `approved`
    gives its ref, and its largest absolute value (`EvidenceIssue.magnitude`), so
    an answer can say whose series falls short and name the largest. The
    executor labels the entities `approved` names none for, such as the
    members of an open population (`unlabelled_series_cells`).
    """
    if evidence.series is None or not evidence.series.num_rows:
        # `None` (the manifest carries no statistics at all) and a table with
        # no rows are the same gap: mandatory metadata is missing, and a
        # check that cannot run is not a passed one, whatever
        # `coverage.on_missing` says.
        return [
            EvidenceIssue(
                code=EvidenceIssueCode.STATISTICS_UNAVAILABLE,
                severity=Severity.ERROR,
                requirement_id=requirement.id,
                detail="the manifest carries no per-series statistics, so coverage cannot be checked",
            )
        ]
    issues: list[EvidenceIssue] = []
    period = requirement.period
    held = held_period(requirement, evidence)
    labels = (
        {bare_dcid(one.ref): one.label for one in approved.entities} if approved is not None else {}
    )
    for one in _series_off_period(evidence.series, held, labels=labels):
        reach = Period(start=one.first_year, end=one.latest_year)
        if not reach.covers(held):
            met = reach.covers(period)
            issues.append(
                EvidenceIssue(
                    code=EvidenceIssueCode.WINDOW_SHORT,
                    # A series covering the period as stated meets it.
                    severity=Severity.WARNING if met else coverage_severity(requirement),
                    requirement_id=requirement.id,
                    detail=(
                        f"series {one.stat_var} for {[entity.ref for entity in one.entities]!r} covers "
                        f"{reach.start}-{reach.end}, "
                        + (
                            f"short of {held.end}, the newest year its retrieval holds"
                            if met
                            else asked_for(period, evidence)
                        )
                    ),
                    found=reach.model_dump(),
                    required=held.model_dump(),
                    stat_var=one.stat_var,
                    entities=one.entities,
                    magnitude=one.magnitude,
                )
            )
        span = one.latest_year - one.first_year + 1
        if one.observations < span:
            issues.append(
                EvidenceIssue(
                    code=EvidenceIssueCode.COVERAGE_GAPS,
                    severity=coverage_severity(requirement),
                    requirement_id=requirement.id,
                    detail=(
                        f"series {one.stat_var} for {[entity.ref for entity in one.entities]!r} has "
                        f"{one.observations} observations across {span} years"
                    ),
                    found=one.observations,
                    required=span,
                    stat_var=one.stat_var,
                    entities=one.entities,
                    magnitude=one.magnitude,
                )
            )
        elif one.observations > span:
            issues.append(
                EvidenceIssue(
                    code=EvidenceIssueCode.GRAIN_AMBIGUOUS,
                    severity=Severity.ERROR,
                    requirement_id=requirement.id,
                    detail=(
                        f"series {one.stat_var} for {[entity.ref for entity in one.entities]!r} has "
                        f"{one.observations} observations across {span} years; the grain is not annual"
                    ),
                    found=one.observations,
                    required=span,
                )
            )
    return issues


# --- Manifest: reading a `get_data` result into evidence ----------------------


def _resolved_stat_vars(trace: Mapping[str, object]) -> tuple[str, ...] | None:
    """The dcids `trace.resolved_stat_vars` binds this spec to, or `None` when the key is absent.

    Upstream states this is every StatVar behind the spec, independent of
    which series actually carried observations, so it is read here as a
    binding and never conflated with `statistics`' coverage. A manifest
    minted before the field existed, or a trace that otherwise carries no
    such key, comes back `None` -- unverified, not an empty binding.
    """
    raw = trace.get("resolved_stat_vars")
    if not isinstance(raw, list):
        return None
    return tuple(
        bare_dcid(str(ref))
        for entry in raw
        if isinstance(entry, Mapping) and (ref := entry.get("ref")) is not None
    )


def _family_member_digest(trace: Mapping[str, object]) -> str | None:
    """`trace.family_member_digest`, or `None` when the trace states none."""
    digest = trace.get("family_member_digest")
    return digest if isinstance(digest, str) and digest else None


def _family_member_count(trace: Mapping[str, object]) -> int | None:
    """`trace.family_member_count`, or `None` when the trace states no whole number."""
    count = trace.get("family_member_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return None
    return count


def _facet_unit(value: object) -> str | StatedUnit | None:
    """The unit a series' facet states: a bare ref, a `{ref, label}` block,
    or the frame grammar's `{currency, prices, base_year, deflation_basis}`
    object, its basis kept and its other members ignored. An object whose
    `currency`, `prices` or `base_year` the grammar rejects is read through its
    `ref` or `label`, and states no unit when it has neither."""
    if isinstance(value, str):
        return value or None
    if not isinstance(value, dict):
        return None
    if "currency" in value:
        with contextlib.suppress(ValidationError):
            return StatedUnit.model_validate(value)
    ref = value.get("ref") or value.get("label")
    return ref if isinstance(ref, str) and ref else None


def _year_of(period: str) -> int | None:
    """The calendar year a period string starts with, or `None` when it has none."""
    head = period[:4]
    return int(head) if head.isdigit() else None


def _window_of(series: pa.Table | None) -> Period | None:
    """The span from the earliest first to the latest last year across `series`."""
    if series is None:
        return None
    first = scalar_kernel("min", _years(_column(series, "first_period"))).as_py()
    latest = scalar_kernel("max", _years(_column(series, "latest_period"))).as_py()
    if first is None or latest is None:
        return None
    return Period(start=first, end=latest)


def _column(series: pa.Table, name: str) -> pa.Array:
    """Column `name` of `series` as one array."""
    return series.column(name).combine_chunks()


def _years(periods: pa.Array) -> pa.Array:
    """`_year_of` of each period, read once per distinct period."""
    distinct = array_kernel("unique", periods)
    years = pa.array([_year_of(period) for period in distinct.to_pylist()], pa.int64())
    return array_kernel("take", years, array_kernel("index_in", periods, value_set=distinct))


def _series_stat_vars(series: pa.Table) -> tuple[str, ...]:
    """The distinct stat_vars `series` carries, bare and sorted."""
    distinct = array_kernel("unique", _column(series, "stat_var")).to_pylist()
    return tuple(sorted({bare_dcid(one) for one in distinct}))


def _series_entities(series: pa.Table) -> tuple[ResolvedEntity, ...]:
    """Every entity `series` names, in first-seen order with repeats dropped;
    several series share one."""
    named = array_kernel("list_flatten", _column(series, "entities"))
    distinct = array_kernel("take", named, unit_codes(named).first_rows)
    return tuple(
        ResolvedEntity(role=entity["role"], ref=entity["ref"], label=entity["ref"])
        for entity in distinct.to_pylist()
    )


class _SeriesUnits(NamedTuple):
    """What the facets of a series table state as their unit.

    `units` holds the readable ones. `mixed_deflation` is set when stated units
    that share a currency, price basis and base year, but state two or more
    distinct `deflation_basis` values the frame grammar names (`DEFLATION_BASES`),
    merged into one. A basis beside none, or beside one the grammar does not
    name, merges without setting it. `unreadable` holds the full JSON of each
    distinct unit that could not be read, and `unreadable_stat_var` the stat_var
    of the first series that states the first of them."""

    units: frozenset[str | StatedUnit] = frozenset()
    mixed_deflation: bool = False
    unreadable: tuple[str, ...] = ()
    unreadable_stat_var: str | None = None


def _series_units(series: pa.Table) -> _SeriesUnits:
    """The units the facets of `series` state, read once per distinct facet."""
    facets = _column(series, "facet")
    distinct = array_kernel("unique", facets).to_pylist()
    units: set[str | StatedUnit] = set()
    unreadable: dict[str, None] = {}
    first_unreadable_facet: str | None = None
    for facet in distinct:
        raw = json.loads(facet).get("unit")
        if unit := _facet_unit(raw):
            units.add(unit)
        elif raw not in (None, "", {}):
            unreadable.setdefault(json.dumps(raw, sort_keys=True))
            first_unreadable_facet = first_unreadable_facet or facet
    stat_var = None
    if first_unreadable_facet is not None:
        stat_var = _column(series, "stat_var")[facets.index(first_unreadable_facet).as_py()].as_py()
    merged, mixed = _collapse_bases(units)
    return _SeriesUnits(frozenset(merged), mixed, tuple(unreadable), stat_var)


def _log_unreadable_units(spec_id: SpecId, read: _SeriesUnits) -> None:
    """One WARNING for a retrieval whose facets state units that could not be read."""
    if read.unreadable:
        logger.warning(
            "%d facet units of source %s could not be read, first on stat_var %s: %s",
            len(read.unreadable),
            spec_id,
            read.unreadable_stat_var,
            truncate(read.unreadable[0], UNREADABLE_UNIT_CHARS),
        )


def _collapse_bases(units: set[str | StatedUnit]) -> tuple[set[str | StatedUnit], bool]:
    """`units` with the stated units that share a currency, price basis and base
    year merged into one, and whether the merge joined two or more distinct
    `deflation_basis` values the frame grammar names (`DEFLATION_BASES`). A
    group whose members state different bases, or a basis beside none or an
    unnamed one, merges into a unit that names none, because the basis is
    wording and the series still state one currency and price basis."""
    groups: dict[tuple[str, str, int | None], list[StatedUnit]] = {}
    for unit in units:
        if isinstance(unit, StatedUnit):
            groups.setdefault((unit.currency, unit.prices, unit.base_year), []).append(unit)
    merged: set[str | StatedUnit] = {unit for unit in units if isinstance(unit, str)}
    mixed = False
    for group in groups.values():
        bases = {unit.deflation_basis for unit in group}
        if len(bases) > 1:
            mixed = mixed or len(bases & DEFLATION_BASES) > 1
            merged.add(group[0].model_copy(update={"deflation_basis": None}))
        else:
            merged.add(group[0])
    return merged, mixed


def _series_off_period(
    series: pa.Table, period: Period, *, labels: Mapping[str, str]
) -> Iterator[SeriesEvidence]:
    """The series whose reach misses `period` or whose count differs from its
    span, in the order of their head rows: the only ones `series_issues`
    reports on.

    A series' rows (`RetrievalEvidence.series`) are read together: it reaches
    from its rows' earliest first year to their latest last year, and counts
    their observations summed, so a series and the estimates continuing it are
    held to the period as one. A series with a first or last period that
    names no year is left out, since neither check can run on it. The rest
    are selected column by column, and only the selected series become
    `SeriesEvidence`, each entity labelled by `labels`, keyed by bare dcid.
    """
    unskipped = pc.ScalarAggregateOptions(skip_nulls=False)
    folded = (
        pa.table(
            {
                "series": _column(series, "series"),
                "first_year": _years(_column(series, "first_period")),
                "latest_year": _years(_column(series, "latest_period")),
                "observations": _column(series, "observations"),
                "maximum_value": _column(series, "maximum_value"),
                "minimum_value": _column(series, "minimum_value"),
            }
        )
        .group_by("series", use_threads=False)
        .aggregate(
            [
                ("first_year", "min", unskipped),
                ("latest_year", "max", unskipped),
                ("observations", "sum"),
                ("maximum_value", "max"),
                ("minimum_value", "min"),
            ]
        )
        .sort_by("series")
    )
    heads = _column(folded, "series")
    first = _column(folded, "first_year_min")
    latest = _column(folded, "latest_year_max")
    observations = _column(folded, "observations_sum")
    covers = array_kernel(
        "and_",
        array_kernel("less_equal", first, period.start),
        array_kernel("greater_equal", latest, period.end),
    )
    span = array_kernel("add", array_kernel("subtract", latest, first), 1)
    # Null where a year is missing, which `filter` drops.
    flagged = array_kernel(
        "or_", array_kernel("invert", covers), array_kernel("not_equal", observations, span)
    )
    rows = array_kernel("filter", pa.array(range(folded.num_rows), pa.int64()), flagged)
    selected_heads = array_kernel("take", heads, rows)
    selected = pa.table(
        {
            "stat_var": array_kernel("take", _column(series, "stat_var"), selected_heads),
            "entities": array_kernel("take", _column(series, "entities"), selected_heads),
            "first_year": array_kernel("take", first, rows),
            "latest_year": array_kernel("take", latest, rows),
            "observations": array_kernel("take", observations, rows),
            "maximum_value": array_kernel("take", _column(folded, "maximum_value_max"), rows),
            "minimum_value": array_kernel("take", _column(folded, "minimum_value_min"), rows),
        }
    )
    for row in selected.to_pylist():
        yield SeriesEvidence(
            stat_var=bare_dcid(row["stat_var"]),
            entities=tuple(
                SeriesEntity(
                    role=entity["role"],
                    ref=entity["ref"],
                    label=labels.get(bare_dcid(entity["ref"])),
                )
                for entity in row["entities"]
            ),
            first_year=row["first_year"],
            latest_year=row["latest_year"],
            observations=row["observations"],
            magnitude=max(abs(row["maximum_value"]), abs(row["minimum_value"])),
        )
