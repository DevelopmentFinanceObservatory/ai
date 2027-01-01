from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from typing import NamedTuple

import pyarrow as pa
import pyarrow.compute as pc
from common.apis.dcid import bare_dcid, is_dcid
from common.apis.identity_view import engine_view
from common.reading.breakdown_labels import Cell
from data_mcp.frames.series_statistics import series_index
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
from harness.pipeline.surface.retrieved import Retrieved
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
    if source.unit_in_force is not None:
        return Unit.model_validate(source.unit_in_force.model_dump())
    return requested_unit(source.identity)


def _stated(unit: Unit | None) -> StatedUnit | None:
    return None if unit is None else StatedUnit.model_validate(unit.model_dump())


def requested_unit(identity: Mapping[str, JsonValue] | None) -> Unit | None:
    """The unit a definition binds by request, which its frame is converted to on fetch.

    `None` when it binds none, or one that is not a single `Unit`, such as a currency named by
    entity role, which resolves per row. Whose prices deflate a constant-price conversion is stated
    by the converted frame's unit cells alone.
    """
    facets = engine_view(identity or {}).get("facets")
    unit = facets.get("unit") if isinstance(facets, Mapping) else None
    request = unit.get("request") if isinstance(unit, Mapping) else None
    if not isinstance(request, dict):
        return None
    try:
        return Unit.model_validate(request)
    except ValidationError:
        return None


def evidence_from_retrieved(
    retrieved: Retrieved, *, series_stats: pa.Table | None = None
) -> RetrievalEvidence:
    """The evidence a `get_data` version result gives about what was retrieved.

    Entities, unit and window come from `series_stats`. `None` or a table with no rows leaves them
    unknown, which `series_issues` reports as unavailable. A `/v2` dataset id names its definition,
    so the result states no identity.
    """
    version = retrieved.version
    read = _series_units(series_stats) if series_stats is not None else _SeriesUnits()
    _log_unreadable_units(version.dataset.id, read)
    # A unit that could not be read leaves the unit unknown even beside readable ones.
    unit = next(iter(read.units)) if len(read.units) == 1 and not read.unreadable else None
    return RetrievalEvidence(
        origin="manifest",
        spec_id=version.dataset.id,
        has_data=version.coverage.rows > 0,
        summed=retrieved.derived.summed if retrieved.derived is not None else None,
        stat_vars=_series_stat_vars(series_stats) if series_stats is not None else (),
        entities=_series_entities(series_stats) if series_stats is not None else (),
        axis_by_column=retrieved.axis_by_column,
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
        provenance_ref="; ".join(one.source for one in version.trace.sources) or None,
        provenance_label=retrieved.citation_text or None,
        window=_window_of(series_stats),
        rows=version.coverage.rows,
        series=None
        if series_stats is None
        else series_stats.append_column("series", series_index(series_stats, continuing=None)),
    )


def read_source_unit(source: SelectedSource) -> UnitReading:
    evidence = evidence_from_source(source)
    return read_unit(evidence, describe_unit(evidence))


def series_rank(finding: EvidenceIssue) -> tuple[bool, float, str, tuple[str, ...]]:
    """Sorts the series of findings, largest first.

    A series is as large as its largest absolute value in any period, so a series of net repayments
    ranks by how far it reaches below zero, and one that stops early keeps the size it reached
    before.
    """
    size = finding.magnitude
    refs = tuple(entity.ref for entity in finding.entities)
    return size is None, -(size or 0.0), finding.stat_var or "", refs


def unlabelled_series_cells(findings: Iterable[EvidenceIssue], *, limit: int) -> list[Cell]:
    """The `(role, dcid)` cells, at most `limit`, of the unlabelled entities the series findings
    name, the largest series' first, since an answer names the largest series that fall short.

    A ref is looked up only if the nodes route accepts it without its `dcid:` marker.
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

    Each series is held to the period alone, so one entity's reach cannot stand in for another's. A
    count short of the span means missing years, with the severity `coverage` asks for. A count
    above it means a grain finer than annual, an error whatever `coverage` says. That reading needs
    a series to have one entity per role: a producer that merged entities would be refused here as a
    grain error.

    A series that covers the stated period but stops before the newest year of an open-ended one is
    a `WARNING`, since it meets the requirement.
    """
    if evidence.series is None or not evidence.series.num_rows:
        # A check that cannot run is not a passed one, whatever `coverage.on_missing` says.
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


def _facet_unit(value: object) -> str | StatedUnit | None:
    """The unit a series' facet states: a bare ref, a `{ref, label}` block, or the frame grammar's
    unit object. An object the grammar rejects is read through its `ref` or `label`, and states
    no unit when it has neither.
    """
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
    head = period[:4]
    return int(head) if head.isdigit() else None


def _window_of(series: pa.Table | None) -> Period | None:
    if series is None:
        return None
    first = scalar_kernel("min", _years(_column(series, "first_period"))).as_py()
    latest = scalar_kernel("max", _years(_column(series, "latest_period"))).as_py()
    if first is None or latest is None:
        return None
    return Period(start=first, end=latest)


def _column(series: pa.Table, name: str) -> pa.Array:
    return series.column(name).combine_chunks()


def _years(periods: pa.Array) -> pa.Array:
    distinct = array_kernel("unique", periods)
    years = pa.array([_year_of(period) for period in distinct.to_pylist()], pa.int64())
    return array_kernel("take", years, array_kernel("index_in", periods, value_set=distinct))


def _series_stat_vars(series: pa.Table) -> tuple[str, ...]:
    distinct = array_kernel("unique", _column(series, "stat_var")).to_pylist()
    return tuple(sorted({bare_dcid(one) for one in distinct}))


def _series_entities(series: pa.Table) -> tuple[ResolvedEntity, ...]:
    named = array_kernel("list_flatten", _column(series, "entities"))
    distinct = array_kernel("take", named, unit_codes(named).first_rows)
    return tuple(
        ResolvedEntity(role=entity["role"], ref=entity["ref"], label=entity["ref"])
        for entity in distinct.to_pylist()
    )


class _SeriesUnits(NamedTuple):
    """What the facets of a series table state as their unit.

    `mixed_deflation` is set when units alike in currency, price basis and base year state two or
    more distinct `deflation_basis` values of `DEFLATION_BASES`. `unreadable` has the JSON of each
    unit that could not be read, and `unreadable_stat_var` the `StatVar` of the first series that
    states the first of them.
    """

    units: frozenset[str | StatedUnit] = frozenset()
    mixed_deflation: bool = False
    unreadable: tuple[str, ...] = ()
    unreadable_stat_var: str | None = None


def _series_units(series: pa.Table) -> _SeriesUnits:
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
    if read.unreadable:
        logger.warning(
            "%d facet units of source %s could not be read, first on stat_var %s: %s",
            len(read.unreadable),
            spec_id,
            read.unreadable_stat_var,
            truncate(read.unreadable[0], UNREADABLE_UNIT_CHARS),
        )


def _collapse_bases(units: set[str | StatedUnit]) -> tuple[set[str | StatedUnit], bool]:
    """`units` with those alike in currency, price basis and base year merged, and whether the merge
    joined two or more distinct named bases.

    A group whose bases differ merges into a unit that names none, because the basis is wording and
    the series still state one currency and price basis.
    """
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
    """The series whose reach misses `period` or whose count differs from its span.

    A series' rows are read together, so a series and the estimates continuing it are held to the
    period as one. A series with a first or last period that names no year is left out, since
    neither check can run on it.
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
