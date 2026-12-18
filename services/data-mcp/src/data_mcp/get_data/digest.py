"""Renders `get_data`'s mint manifest into the model-facing digest.

On a successful call, this digest is the entire model-facing surface. The
harness reads `structuredContent` in code, so a model only ever sees this
digest. `harness.studio.clients.executor.McpExecutor._get_data` takes the mint manifest
for the provenance store and the frame reference, then answers the graph
with `manifest_summary`'s one line, and `harness.pipeline.execution.run` records this digest
text as its step's `StepRecord.digest` for `narrate` to read. So whatever
this module doesn't render into the digest text, a successful `get_data`
call never puts in front of the model at all.

A refusal is the other half of that boundary. The actionable recovery
grammar rides `structuredContent`, and `McpExecutor` merges it into the
graph's typed refusal (`code`, `retry_mode`, `fix`), and that is what
reaches the model.

Scope for this module: the lead line that names the data and what it covers, the
group totals and the split of a frame too wide to list series by series, the
components of a composite frame, the source line and caveats, the partial and
projected years worth stating, any dropped-role, remint-persistence or
degraded-frame notes, and the warnings a model reads. The series lines are
`data_mcp.get_data.statistics_digest`'s.

Deliberately independent of `data_mcp.search.digest`: that module parses the Search
API's resolve envelope (`resolved.coverage["kind"]`/`["has_data"]`, `.get()`
on a facet value that is always a mapping there), shapes a manifest doesn't
have. `strip_manifest`'s `CoverageModel` carries `{rows, dimensions, window}`
with neither `kind` nor `has_data`, and a manifest's facet values are plain
strings, so reusing `data_mcp.search.digest`'s renderers here would either silently
misrender ("no data" on every frame) or raise (`AttributeError` on a bare
string). `data_mcp.get_data.statistics_digest.compose_get_data_digest` is the entry
point.
"""

from __future__ import annotations

import itertools
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple, cast

from common.apis.composite import ManifestComponent, manifest_components, year_spans, years_of
from common.apis.dcid import ENTITY_DCID_MARKER
from common.apis.held_back import served_window
from common.apis.identity_view import engine_view, identity_window
from common.reading.breakdown_labels import BREAKDOWN_COLUMN_PREFIX
from common.reading.figures import SERIES_LINE_CAP
from common.reading.held_note import held_sentence, pertinent, reached_runs
from common.reading.lists import joined
from common.reading.periods import span_words, states_span
from common.reading.role_nouns import residual_members_text, role_nouns
from dfo_analysis_engine.vocabulary.place_type import IDENTITY_KEY_AXES, WHOLE_SIDE_POPULATIONS

from data_mcp.get_data.manifest import (
    CitationModel,
    CoverageDimension,
    CoverageModel,
    Manifest,
    PartyTotalsLeftOut,
    SeriesStatisticsModel,
    WarningModel,
)
from data_mcp.refusals.result_bound import MAX_RESULT_BYTES
from data_mcp.upstream.version_description import DescribedRef, VersionDescription, party_kinds

# The digest carries statistics for up to this many series
# (`common.reading.figures.SERIES_LINE_CAP`); past it, the lead and the split say what
# the data covers instead (`split_line`).
STATISTICS_SERIES_CAP = SERIES_LINE_CAP

# At most this many entities are named in the lead line; past it the role's members are
# counted instead ("54 places"). Resolving a region can expand to dozens of member dcids
# (e.g. "Africa" resolves to roughly 54 countries), and naming all of them would let one
# role's breadth dominate the sentence.
_NAMED_ENTITY_CAP = 8

# At most this many group totals are named per role in the line that says which apis
# left out of the frame; past it they are only counted.
_LEFT_OUT_TOTALS_CAP = 10

# At most this many source labels are named in the citation line; past it they are
# only counted. A frame merged across several providers carries one source per
# provider, and naming all of them would let the citation line grow with the frame.
_CITATION_SOURCE_CAP = 5

# The manifest warning apis added, on versions stored before descriptions, when a
# summed mint added more than one StatVar into the series it labels `dcid:<spec_id>`.
# Its message carries the count of StatVars summed, and it renders beside the other
# warnings at the end.
STAT_VARS_SUMMED = "stat_vars_summed"

# What the digest calls each component role apis composes a frame from.
_COMPONENT_NOUNS = {
    "bilateral": "bilateral",
    "imputed": "imputed multilateral",
    "headline_net": "net flows",
    "headline_ge": "grant equivalents",
}

# The coverage dimension apis counts after every declared role column.
_YEARS_DIMENSION = "years"

# The word that ties a count of a role's members to the data, by the role's flow axis:
# "from 74 providers", "to 12 recipients", "for 54 places".
_AXIS_PREPOSITIONS = {"origin": "from", "destination": "to"}

# The order the lead names bound members in, by the word that ties them to the data.
_PREPOSITIONS = ("from", "to", "for")

# The lead's subject when neither a family, a title nor a measure names the data.
_NO_SUBJECT = "The data"


@dataclass(frozen=True, kw_only=True)
class BreakdownLevel:
    """The code system and hierarchy level a `get_data(breakdown=...)` mint summed the
    family within. Built by `get_data/tool.py` from its `Breakdown` argument."""

    code_system: str
    level: int


@dataclass(frozen=True, kw_only=True)
class SummedFamily:
    """The family a summed mint added into one series per entity.

    `ref` is the `stat_var` every summed series carries, `dcid:<spec_id>`. `label` is
    the family's name, the version description's title, `None` when the description
    was not read or its title is a gap. `count` is how many StatVars with data were
    summed, `None` when the trace records no member's rows.
    """

    ref: str
    label: str | None
    count: int | None


def summed_family(
    manifest: Manifest,
    *,
    frame_summed: bool | None,
    series_stats: Sequence[SeriesStatisticsModel] | None,
    description: VersionDescription | None,
) -> SummedFamily | None:
    """The family `manifest`'s version summed, or `None` when it summed nothing.

    apis gives a summed series the family ref `dcid:<spec_id>` as its `stat_var`,
    and no other series carries it, so a frame holding that ref summed its family.
    `frame_summed` says whether the frame this call read holds it
    (`MaterialisationOutcome.family_summed`); when this call read no frame, the
    fetched statistics rows say instead. The count is the trace's members with rows,
    the count apis' `sum_variables` step states. Only the name comes from
    `description`, its title unless the title is a gap.
    """
    ref = f"dcid:{manifest.definition.spec_id}"
    if frame_summed is None:
        frame_summed = any(series.stat_var == ref for series in series_stats or ())
    if not frame_summed:
        return None
    label = None
    if description is not None and "title" not in description.gaps:
        label = description.title or None
    return SummedFamily(ref=ref, label=label, count=_members_with_rows(manifest.trace) or None)


def _members_with_rows(trace: Mapping[str, object]) -> int:
    """How many of the trace's `resolved_stat_vars` hold rows, by their
    `observation_count`."""
    entries = trace.get("resolved_stat_vars")
    if not isinstance(entries, list):
        return 0
    return sum(
        1
        for entry in entries
        if isinstance(entry, Mapping)
        and isinstance(rows := entry.get("observation_count"), int)
        and rows > 0
    )


def statistics_needs_fetch(series_count: int | None) -> bool:
    """True when `compose_get_data_digest` will use fetched per-series rows for `series_count`.

    `get_data/tool.py` calls this before touching the network, so a call
    whose count is `None` (an old record), `0`, or past
    `STATISTICS_SERIES_CAP` never fetches the statistics artifact at all --
    the digest renders a count-only line, or nothing, from `series_count`
    alone in every one of those cases.
    """
    return series_count is not None and 0 < series_count <= STATISTICS_SERIES_CAP


def family_name(summed: SummedFamily, citation: CitationModel) -> str:
    """What the digest calls a summed family: its label, else the family of the sources
    the manifest cites, else the requested StatVar family."""
    if summed.label:
        return summed.label
    sources = list(dict.fromkeys(source.label for source in citation.sources if source.label))
    if sources:
        return f"the {_named_or_counted(sources, _NAMED_ENTITY_CAP, 'sources')} family"
    return "the requested StatVar family"


def breakdown_line(breakdown: BreakdownLevel, *, description: VersionDescription | None) -> str:
    """What a step filters on to pick a breakdown frame's codes: the column holding each
    row's code, written as a handle, with the codes named by `code_system_nouns`."""
    singular, plural = code_system_nouns(breakdown, description)
    held = singular if singular == "code" else f"{singular} code"
    return (
        f"To pick {plural}, filter on the column `{BREAKDOWN_COLUMN_PREFIX}"
        f"{breakdown.code_system}`, which holds each row's {held}."
    )


def code_system_nouns(
    breakdown: BreakdownLevel, description: VersionDescription | None
) -> tuple[str, str]:
    """The nouns for a breakdown's codes: the description's label for the property of
    its code system ("sector"), else "code"."""
    for entry in description.about.varies if description is not None else ():
        if entry.property.ref == breakdown.code_system and (
            label := _property_noun(entry.property)
        ):
            return label, _plural(label)
    return "code", "codes"


def _property_noun(prop: DescribedRef) -> str | None:
    """A described property's label, `None` when it has none or apis labelled it by
    its own dcid, which is no word for its members."""
    label = prop.label
    return label if label and label != prop.ref else None


def split_coverage_warnings(
    warnings: Sequence[WarningModel],
) -> tuple[list[WarningModel], list[WarningModel]]:
    """`warnings` split into ones that qualify the served coverage and the rest.

    A coverage-scope warning's code starts with `coverage_` (for example
    `coverage_below_scope`, raised when the served window falls short of the
    requested one) and belongs beside the coverage line it qualifies, ahead
    of statistics computed only over the served rows. Every other warning
    keeps its place at the end of the digest.
    """
    coverage_warnings = [w for w in warnings if w.code.startswith("coverage_")]
    other_warnings = [w for w in warnings if not w.code.startswith("coverage_")]
    return coverage_warnings, other_warnings


def lead_line(
    manifest: Manifest,
    *,
    labels: Mapping[str, str],
    description: VersionDescription | None,
    unit: str | None,
    family: str | None = None,
    family_titled: bool = False,
    breakdown: BreakdownLevel | None = None,
) -> str:
    """The sentence naming what the data is and what it covers, such as "Net ODA to Kenya
    in 2024, in US dollars, from 74 providers."

    The subject is the summed `family` when the frame summed one, else the description's
    title, else its measure. Each place or party the identity binds that the description
    does not state as fixed follows by its label in `labels`, after the word for its flow
    direction (`_bound_entities`): "from France to Kenya", "for Kenya and Uganda". A
    subject that is neither a title nor a measure, "The data" or an unlabelled family
    ("The OECD DAC2a family", `family_titled` false), says the data is flows before a
    flow's parties: "The data on flows to Kenya". Then the years served, unless the
    subject states them already (a requested range the source fell short of reads
    "requested 2010 to 2023, but the source has 2012 to 2023"), `unit`, the label every
    series shares, and a count of each role the identity leaves open
    (`_role_count`). A summed frame says what it summed.
    """
    identity = manifest.definition.identity
    pieces = [_subject(description, family=family)]
    fixed = {entry.value.ref for entry in description.about.fixed} if description else set()
    if named := _bound_entities(manifest, labels=labels, fixed=fixed):
        flow = named.startswith(("from ", "to "))
        bare = (family is not None and not family_titled) or pieces[0] == _NO_SUBJECT
        pieces[0] += f" on flows {named}" if flow and bare else f" {named}"
    span = _span_text(manifest.coverage, identity_window(identity))
    if span and not states_span(pieces[0], span):
        pieces.append(span)
    if unit:
        pieces.append(f"in {unit}")
    bound = _bound_roles(identity)
    roles = _role_dimensions(manifest.coverage, breakdown=breakdown)
    pieces.extend(
        _role_count(dim, description)
        for dim in roles
        if dim.count > 1 and not _is_bound(dim, bound)
    )
    if family is not None:
        grain = joined([role_nouns(dim.label, _stated_noun(dim))[0] for dim in roles]) or "place"
        if breakdown is None:
            pieces.append(f"summed over its measures into one total per {grain}")
        else:
            # The description names no level, so the level is left to the codes.
            noun = code_system_nouns(breakdown, description)[0]
            pieces.append(f"summed over its measures within each {noun}")
    return ", ".join(pieces) + "."


def _subject(description: VersionDescription | None, *, family: str | None) -> str:
    if family is not None:
        subject = family
    elif description is not None and description.title and "title" not in description.gaps:
        subject = description.title
    elif description is not None and description.about.measure and description.about.measure.label:
        subject = description.about.measure.label
    else:
        return _NO_SUBJECT
    return subject[:1].upper() + subject[1:]


def _bound_entities(
    manifest: Manifest, *, labels: Mapping[str, str], fixed: set[str]
) -> str | None:
    """The places and parties the identity binds that are not in `fixed`, as words that
    keep the flow's direction: the origin's after "from", the destination's after "to",
    and any other role's after "for", in that order ("from France to Kenya"). Each role's
    members read by label when it binds at most `_NAMED_ENTITY_CAP`, else as their count
    and noun ("54 places"), so no role is named by a sample of its members."""
    entities = engine_view(manifest.definition.identity).get("entities")
    if not isinstance(entities, Mapping):
        return None
    by_preposition: dict[str, list[str]] = {preposition: [] for preposition in _PREPOSITIONS}
    seen: set[str] = set()
    for role, dcids in entities.items():
        if not isinstance(dcids, list):
            continue
        refs = [r for r in dcids if isinstance(r, str) and r not in fixed and r not in seen]
        seen.update(refs)
        parts = by_preposition[preposition_of(manifest.coverage, role)]
        if len(refs) > _NAMED_ENTITY_CAP:
            parts.append(f"{len(refs)} {member_nouns(manifest.coverage, role)[1]}")
        else:
            parts.extend(labels.get(r, r.removeprefix(ENTITY_DCID_MARKER)) for r in refs)
    phrases = [
        f"{preposition} {joined(parts)}" for preposition, parts in by_preposition.items() if parts
    ]
    return " ".join(phrases) or None


def preposition_of(coverage: CoverageModel, role: str) -> str:
    """The word that ties `role`'s members to the data by its flow axis (`role_axis`):
    "from" on the origin, "to" on the destination, "for" on any other."""
    return _AXIS_PREPOSITIONS.get(role_axis(coverage, role) or "", "for")


def role_axis(coverage: CoverageModel, role: str) -> str | None:
    """The flow axis of the role named `role` by its column or axis: the axis its coverage
    dimension states, else the axis `IDENTITY_KEY_AXES` gives the column or `role`."""
    for dim in coverage.dimensions:
        if role in (dim.label, dim.axis):
            return _dimension_axis(dim)
    return IDENTITY_KEY_AXES.get(role)


def _dimension_axis(dim: CoverageDimension) -> str | None:
    """The flow axis `dim` states, else the one `IDENTITY_KEY_AXES` gives its column."""
    return dim.axis or IDENTITY_KEY_AXES.get(dim.label)


def member_nouns(coverage: CoverageModel, role: str) -> tuple[str, str]:
    """The nouns for the members of the role the identity binds as `role`, by its
    coverage dimension's column or flow axis."""
    for dim in coverage.dimensions:
        if role in (dim.label, dim.axis):
            return role_nouns(dim.label, _stated_noun(dim))
    return role_nouns(role)


def _bound_roles(identity: Mapping[str, Any]) -> set[str]:
    """The roles, by flow axis or column, the identity binds to entities."""
    entities = engine_view(identity).get("entities")
    if not isinstance(entities, Mapping):
        return set()
    return {role for role, dcids in entities.items() if isinstance(dcids, list) and dcids}


def _is_bound(dim: CoverageDimension, bound: set[str]) -> bool:
    return dim.label in bound or (dim.axis is not None and dim.axis in bound)


def _span_text(coverage: CoverageModel, requested_window: object) -> str:
    """The years served as words, naming a requested range the source fell short of.
    Only a `range` request names years; `all` and `latest` leave the served years alone."""
    window = coverage.window
    if window is not None:
        window = served_window(window, coverage.held_back)
    served = span_words(*_ends(window))
    if isinstance(requested_window, Mapping) and requested_window.get("kind") == "range":
        requested = span_words(*_ends(cast("Mapping[str, object]", requested_window)))
        if requested and requested != served:
            if not served:
                return f"requested {requested}"
            return f"requested {requested}, but the source has {served}"
    return served


def _ends(window: Mapping[str, object] | None) -> tuple[object, object]:
    if not window:
        return None, None
    return window.get("start_year"), window.get("end_year")


def _role_dimensions(
    coverage: CoverageModel, *, breakdown: BreakdownLevel | None
) -> list[CoverageDimension]:
    """The coverage dimensions that count a role's members: every one but the years and
    a breakdown's code column."""
    code_column = None if breakdown is None else f"stat_var_{breakdown.code_system}"
    return [dim for dim in coverage.dimensions if dim.label not in (_YEARS_DIMENSION, code_column)]


def _role_count(dim: CoverageDimension, description: VersionDescription | None) -> str:
    """How many members an open role holds, such as "from 74 providers" or "to 141
    recipients and 25 unallocated amounts": the parties, then the residuals in search's
    words, when the description states the role's party kinds, else every member. Group
    totals are in neither count (`group_totals_lines` states them)."""
    nouns = role_nouns(dim.label, _stated_noun(dim))
    count = _listed_count(dim, description)
    text = f"{count} {nouns[0] if count == 1 else nouns[1]}"
    kinds = _role_kinds(description, dim.label)
    if kinds is not None and kinds.residuals:
        text += f" and {residual_members_text(_dimension_axis(dim), kinds.residuals, nouns)}"
    return f"{_AXIS_PREPOSITIONS.get(_dimension_axis(dim) or '', 'for')} {text}"


def _listed_count(dim: CoverageDimension, description: VersionDescription | None) -> int:
    """A role's parties when the description states its party kinds, else every member."""
    kinds = _role_kinds(description, dim.label)
    return dim.count if kinds is None else kinds.parties


def _stated_noun(dim: CoverageDimension) -> dict[str, str] | None:
    """The nouns apis states for `dim`'s members, as `role_nouns` reads them."""
    return None if dim.noun is None else dim.noun.model_dump()


@dataclass(frozen=True, kw_only=True)
class _RoleKinds:
    """A role's members split by party kind: its `parties`, its `residuals`, and `totals`
    group totals adding up parties already listed, one of them labelled `example`."""

    parties: int
    residuals: int
    totals: int
    example: str | None


def _role_kinds(description: VersionDescription | None, role: str) -> _RoleKinds | None:
    """The description's party-kind counts for `role` when it states them, else `None`,
    and the role's members are counted as one."""
    if description is None:
        return None
    kinds = party_kinds(description, role)
    if kinds is None:
        return None
    return _RoleKinds(
        parties=kinds.party,
        residuals=kinds.residual,
        totals=kinds.total,
        example=None if kinds.example_total is None else kinds.example_total.label,
    )


def group_totals_lines(
    coverage: CoverageModel, *, description: VersionDescription | None
) -> list[str]:
    """One sentence per role holding group totals beside its parties, such as "The data
    also has 14 group totals, such as "DAC countries", that add up providers already
    listed. top_n and total_by leave them out.", from the description's party-kind
    counts. Without a labelled total the sentence names no example."""
    lines = []
    for dim in coverage.dimensions:
        kinds = _role_kinds(description, dim.label)
        if kinds is None or not kinds.totals:
            continue
        plural = role_nouns(dim.label, _stated_noun(dim))[1]
        if kinds.totals == 1:
            named = f', "{kinds.example}",' if kinds.example else ""
            lines.append(
                f"The data also has 1 group total{named} that adds up {plural} already "
                "listed. top_n and total_by leave it out."
            )
            continue
        named = f', such as "{kinds.example}",' if kinds.example else ""
        lines.append(
            f"The data also has {kinds.totals} group totals{named} that add up {plural} "
            "already listed. top_n and total_by leave them out."
        )
    return lines


def split_line(
    coverage: CoverageModel,
    *,
    description: VersionDescription | None,
    series_count: int,
    measures: int,
    summed: bool = False,
    breakdown: BreakdownLevel | None = None,
) -> str | None:
    """What a frame too wide to list series by series is split by, such as "The data is
    split by 29 providers, 19 sectors, 9 modalities, and 2 instruments, and 161
    combinations have data.", largest first.

    The split is every frame role that varies, by `role_nouns` and the lead's count
    (`_listed_count`); a breakdown's code column, by the description's noun for its
    code system; and, for a frame that did not sum its measures, the description's
    `about.varies` entries that are not frame roles and carry a label of their own, else
    the frame's `measures` (`frame_measures`) when it holds more than one. A summed frame keeps none of the measures the description
    of its pre-roll-up version splits by. A split on one axis that accounts for every
    series ends there, and `None` when that axis is a role the lead already counts. A
    frame with no split known says only how many combinations have data.
    """
    roles = _role_dimensions(coverage, breakdown=breakdown)
    columns = {dim.label for dim in roles}
    axes = [
        (_listed_count(dim, description), role_nouns(dim.label, _stated_noun(dim))[1], True)
        for dim in roles
        if dim.count > 1
    ]
    if breakdown is not None:
        code_column = f"{BREAKDOWN_COLUMN_PREFIX}{breakdown.code_system}"
        plural = code_system_nouns(breakdown, description)[1]
        axes += [
            (dim.count, plural, False)
            for dim in coverage.dimensions
            if dim.label == code_column and dim.count > 1
        ]
    if not summed:
        # apis leaves a count unknown only on a role, which the frame's own columns count.
        measure_axes = [
            (entry.count, _plural(label), False)
            for entry in (description.about.varies if description is not None else ())
            if (label := _property_noun(entry.property)) is not None
            and entry.property.ref not in columns
            and (breakdown is None or entry.property.ref != breakdown.code_system)
            and entry.count is not None
            and entry.count > 1
        ]
        if not measure_axes and measures > 1:
            measure_axes = [(measures, "measures", False)]
        axes += measure_axes
    combinations = f"{series_count} combinations have data"
    if not axes:
        return f"{combinations[:1].upper()}{combinations[1:]}."
    axes.sort(key=lambda axis: -axis[0])
    split = joined([f"{count} {noun}" for count, noun, _ in axes])
    if len(axes) == 1 and axes[0][0] == series_count:
        return None if axes[0][2] else f"The data is split by {split}."
    return f"The data is split by {split}, and {combinations}."


def frame_measures(trace: Mapping[str, object]) -> int:
    """How many StatVars the frame holds rows of: the trace's `resolved_stat_vars` with
    rows, else, for a composite frame, the distinct members of the components that
    hold rows."""
    if with_rows := stat_vars_with_rows(trace):
        return len(with_rows)
    members = {
        ref
        for component in manifest_components(trace)
        if component.rows > 0
        for ref in component.stat_vars
    }
    return len(members)


def stat_vars_with_rows(trace: Mapping[str, object]) -> list[str]:
    """The refs of the trace's `resolved_stat_vars` that hold rows."""
    entries = trace.get("resolved_stat_vars")
    if not isinstance(entries, list):
        return []
    return [
        entry["ref"]
        for entry in entries
        if isinstance(entry, Mapping)
        and isinstance(entry.get("ref"), str)
        and isinstance(rows := entry.get("observation_count"), int)
        and rows > 0
    ]


def _plural(noun: str) -> str:
    """The plural of a description's property label, such as "sector" or "modality"."""
    if noun.endswith("y") and noun[-2:-1] not in ("a", "e", "i", "o", "u", ""):
        return f"{noun[:-1]}ies"
    if noun.endswith(("s", "x", "ch", "sh")):
        return f"{noun}es"
    return f"{noun}s"


def render_dcids(dcids: Sequence[Any], entity_labels: Mapping[str, str]) -> str:
    """`dcids` by label, in full up to `_NAMED_ENTITY_CAP`, else counted as places."""
    names = [dcid if not isinstance(dcid, str) else entity_labels.get(dcid, dcid) for dcid in dcids]
    return _named_or_counted([str(name) for name in names], _NAMED_ENTITY_CAP, "places")


def _named_or_counted(items: Sequence[str], cap: int, plural: str) -> str:
    """`items` joined in full when there are at most `cap`, else their count and
    `plural` ("54 places"), so a line never names a sample of a set."""
    if len(items) > cap:
        return f"{len(items)} {plural}"
    return joined(list(items))


def held_line(manifest: Manifest) -> str | None:
    """One sentence per partial or projected run worth stating (`held_note.held_sentence`):
    each run the read's window reaches that the request's own window overlaps
    (`held_note.pertinent`). A range ending before a left-out year says nothing of it."""
    requested = identity_window(manifest.definition.identity)
    runs = reached_runs(manifest.coverage.model_dump(mode="json"))
    sentences = [held_sentence(run) for run in runs if pertinent(run, requested)]
    return " ".join(dict.fromkeys(sentences)) or None


def components_lines(components: Sequence[ManifestComponent]) -> list[str]:
    """The line stating a composite frame's components, none for a frame of fewer than
    two.

    Each component reads as its role, its rows, the years it serves, the zeros written
    for it and the years left out of it, all as counts and year spans. Components serving
    disjoint years are spliced, and the line names each year the measure changes at, so
    a change across it is read as comparing two measures.
    """
    if len(components) < 2:
        return []
    line = "Components: " + " · ".join(_component_piece(c) for c in components) + "."
    served = sorted(
        (component for component in components if component.periods),
        key=lambda component: component.periods[0][0],
    )
    years = [years_of(component.periods) for component in served]
    spliced = len(served) > 1 and sum(len(held) for held in years) == len(set().union(*years))
    if spliced:
        breaks = [
            f"between {max(before)} and {min(after)}, from {_component_noun(earlier)} to "
            f"{_component_noun(later)}"
            for (earlier, before), (later, after) in itertools.pairwise(
                zip(served, years, strict=True)
            )
        ]
        line += (
            f" The measure changes {'; and '.join(breaks)}: a change across those years "
            "compares two measures."
        )
    return [line]


def _component_piece(component: ManifestComponent) -> str:
    """One component as the components line states it."""
    row_word = "row" if component.rows == 1 else "rows"
    piece = f"{_component_noun(component)} {component.rows} {row_word}"
    if component.periods:
        piece += f", {_spans_text(component.periods)}"
    if component.zero_rows:
        piece += f", {component.zero_rows} of them zeros written where its table reports nothing"
    if component.dropped_years:
        dropped = sorted(set(component.dropped_years))
        year_word = "year" if len(dropped) == 1 else "years"
        piece += (
            f", {len(dropped)} {year_word} left out ({_spans_text(year_spans(dropped))}) as "
            "outside the years every component covers"
        )
    return piece


def _component_noun(component: ManifestComponent) -> str:
    return _COMPONENT_NOUNS.get(component.role, component.role)


def _spans_text(spans: Sequence[tuple[int, int]]) -> str:
    return ", ".join(str(first) if first == last else f"{first}-{last}" for first, last in spans)


def citation_line(citation: CitationModel) -> str:
    labels = _named_or_counted(
        [source.label for source in citation.sources], _CITATION_SOURCE_CAP, "sources"
    )
    if not citation.text:
        return f"Source: {labels}."
    return f"Source: {citation.text} ({labels})." if labels else f"Source: {citation.text}."


def description_lines(description: VersionDescription, *, caveats: Sequence[str]) -> list[str]:
    """The source line, then `caveats`, the description's caveats `budgeted_notes`
    prints in full, in one line when there are any."""
    # `cite.text` is the composer's citation line, which names every source.
    lines = [f"Source: {description.cite.text}."]
    if caveats:
        lines.append(f"Caveats: {' '.join(caveats)}")
    return lines


def left_out_totals_lines(
    entries: Sequence[PartyTotalsLeftOut],
    entity_labels: Mapping[str, str],
    *,
    coverage: CoverageModel,
    source_names: Mapping[str, str],
    cited: Collection[str],
) -> list[str]:
    """The lines naming the group totals apis left out of the frame on each party role
    (`options.without_party_totals`), one per entry, each total by its label when this call
    resolved it. The population a search names for a side's whole total follows the last line
    of the role, once however many datasets the role lost totals in."""
    last_of_role = {entry.role: index for index, entry in enumerate(entries)}
    # The frame's datasets as far as the manifest shows them: those it cites, those the
    # cut names, and the rows that carry none.
    datasets = len(
        {source_key(ref) for ref in cited}
        | {source_key(entry.provenance) for entry in entries if entry.provenance}
    ) + any(
        "provenance" in entry.model_fields_set and entry.provenance is None for entry in entries
    )
    lines = []
    for index, entry in enumerate(entries):
        line = _left_out_totals_line(
            entry,
            entity_labels,
            coverage=coverage,
            source_names=source_names,
            datasets=datasets,
        )
        population = WHOLE_SIDE_POPULATIONS.get(entry.role)
        if population is not None and last_of_role[entry.role] == index:
            line = (
                f"{line} For the total across the whole side, search again naming the "
                f'population ("{population}") with no operation over that side.'
            )
        lines.append(line)
    return lines


def _left_out_totals_line(
    left_out: PartyTotalsLeftOut,
    entity_labels: Mapping[str, str],
    *,
    coverage: CoverageModel,
    source_names: Mapping[str, str],
    datasets: int,
) -> str:
    """The line naming the group totals one entry left out of its party role, the role by
    the nouns for its members (`member_nouns`), such as "among providers". The entry's
    scope follows the role: a provenance names the dataset by the name the Source line
    gives it (`source_names`, keyed by `source_key`), else "the frame's dataset" for a
    frame of one dataset (`datasets`) and "one of the frame's datasets" for one of more, since the totals may hold rows in another; a null provenance says the rows carry no
    dataset; an entry recorded without the key comes from a trace whose cut covered every
    dataset, so it names none."""
    totals = [entity_labels.get(ref, ref) for ref in left_out.entities]
    noun = "group total" if len(totals) == 1 else "group totals"
    if "provenance" not in left_out.model_fields_set:
        scope = ""
    elif left_out.provenance is None:
        scope = " in the rows that carry no dataset"
    elif name := source_names.get(source_key(left_out.provenance)):
        scope = f" in {name}"
    else:
        # The totals may hold rows in the frame's other datasets, so the line keeps its
        # scope without a name.
        scope = " in the frame's dataset" if datasets == 1 else " in one of the frame's datasets"
    # Past the cap the count stands alone, so no sample of the totals is named.
    names = f" ({joined(totals)})" if len(totals) <= _LEFT_OUT_TOTALS_CAP else ""
    plural = member_nouns(coverage, left_out.role)[1]
    return (
        f"Left out of the frame: {len(totals)} {noun} among {plural}{scope}"
        f"{names}; the frame holds the other {plural}."
    )


def source_key(ref: str) -> str:
    """A provenance or source ref without its `provenance/` prefix, so a trace's
    provenance and a cited source's ref match in either form."""
    return ref.removeprefix("provenance/")


def dropped_role_line(role: str, *, coverage: CoverageModel) -> str:
    """The note that this call's `entities` left a role the base definition bound open,
    the role by the nouns for its members (`member_nouns`)."""
    singular, plural = member_nouns(coverage, role)
    return (
        f"Note: this call's entities did not restate the {plural} the definition named, "
        f"so the new definition covers every {singular}."
    )


def remint_persist_failed_line() -> str:
    return (
        "Note: this call made a new spec_id and could not confirm that the definition "
        "store holds it. This frame works now, but a later get_data call "
        "passing this spec_id may refuse definition_not_held."
    )


# A `get_data` with the same arguments names the same frame_ref and reads the store
# first (`materialise_and_register`), so it confirms the columns.
DEGRADED_FRAME_NOTE = (
    "Note: this call could not read the frame's rows, so its columns are unconfirmed. "
    "Call get_data again with the same arguments to confirm them."
)


def warning_refs(warnings: Sequence[WarningModel]) -> list[str]:
    """Every ref the counted fields of `warnings` name, once each, in the order
    `labelled_warnings` names them."""
    refs = (
        ref
        for warning in warnings
        for field in _counted_fields(warning)
        if _names_whole(field)
        for ref, _ in field.named
    )
    return list(dict.fromkeys(refs))


class _CountedField(NamedTuple):
    """One counted field of a warning: the noun its sentence opens with, how many things
    it counts, and the `(ref, years)` of those it names, `years` empty for every field
    but `omitted_entity_years`."""

    noun: str
    count: int
    named: Sequence[tuple[str, Sequence[str]]]


def _counted_fields(warning: WarningModel) -> list[_CountedField]:
    """The counted fields `warning` carries, in the order they are rendered."""
    fields = [
        _CountedField(noun, counted.count, [(ref, ()) for ref in counted.refs])
        for noun, counted in (
            ("Series at another frequency", warning.off_cadence_members),
            ("Series with no observation in the requested years", warning.out_of_window_members),
            ("Entities with no observation", warning.unserved_entities),
            ("Entities left out", warning.omitted_entities),
        )
        if counted is not None
    ]
    if (entity_years := warning.omitted_entity_years) is not None:
        named = [(entity.ref, entity.years) for entity in entity_years.entities]
        fields.append(_CountedField("Entities left out", entity_years.count, named))
    return fields


def _names_whole(field: _CountedField) -> bool:
    """Whether `field` names every thing it counts, and no more than `_NAMED_ENTITY_CAP`."""
    return bool(field.named) and field.count <= min(len(field.named), _NAMED_ENTITY_CAP)


def _counted_field_sentence(field: _CountedField, labels: Mapping[str, str]) -> str | None:
    """`field`'s noun and the names of the things it counts, each with its years, when it
    names every one of them and they number at most `_NAMED_ENTITY_CAP`. Else `None`: the
    warning's message states the count, and a sample of the names would read as the whole."""
    if not _names_whole(field):
        return None
    names = []
    for ref, years in field.named:
        name = labels.get(ref) or ref.removeprefix(ENTITY_DCID_MARKER)
        names.append(f"{name} ({', '.join(years)})" if years else name)
    return f"{field.noun}: {joined(names)}."


def labelled_warnings(
    warnings: Sequence[WarningModel], labels: Mapping[str, str]
) -> list[WarningModel]:
    """`warnings`, each message followed by a sentence for each counted field its warning
    carries that names all it counts, up to `_NAMED_ENTITY_CAP`, naming the field's refs
    by `labels` and a ref outside them by its bare dcid.

    apis' messages state counts only and leave the naming to the reader. `get_data`
    labels the manifest once, and its digest and returned manifest both carry these
    messages, so the harness's card copy reads the names the digest does. A warning with
    no counted field keeps its message, and every warning keeps its fields.
    """
    return [
        warning.model_copy(update={"message": _labelled_message(warning, labels)})
        for warning in warnings
    ]


def _labelled_message(warning: WarningModel, labels: Mapping[str, str]) -> str:
    sentences = (_counted_field_sentence(field, labels) for field in _counted_fields(warning))
    return " ".join([warning.message, *(sentence for sentence in sentences if sentence)])


# The most warnings and caveats a digest prints in full, together. Past it, the rest are
# counted by kind (`budgeted_notes`).
NOTE_ITEM_BUDGET = 12

# The most characters the warnings and caveats a digest prints in full take, together:
# a 32nd of the bound on one tool result (`MAX_RESULT_BYTES`), at the 6 bytes a
# character takes at most as JSON (a control character escaped as `\u00XX`). So the
# notes cannot carry a successful mint's result past that bound, whatever apis sends.
NOTE_CHAR_BUDGET = MAX_RESULT_BYTES // 32 // 6


@dataclass(frozen=True, kw_only=True)
class Notes:
    """The warnings and caveats a digest prints in full, by the section each belongs to,
    and `rest`, the line counting those past the budget by kind, `None` when all print."""

    coverage: list[str]
    caveats: list[str]
    summed: list[str]
    other: list[str]
    rest: str | None


def budgeted_notes(
    *,
    coverage: Sequence[WarningModel],
    caveats: Sequence[str],
    summed: Sequence[WarningModel],
    other: Sequence[WarningModel],
) -> Notes:
    """The digest's warnings and caveats, printed in full within `NOTE_ITEM_BUDGET` items
    and `NOTE_CHAR_BUDGET` characters together, and the rest counted.

    A warning apis repeats word for word, once for each member or entity it raised it
    on, states one fact, so it prints once. Notes are taken
    in the order the digest prints them, coverage warnings, caveats, the summed warning,
    then the rest, each printing in full until the next would pass either budget. Every
    note from there on is counted, warnings apart from caveats, in the line `rest`:
    "And 14 more warnings." So the digest
    states each note in full or counts it, and never a sample of them.
    """
    sections = [
        [(warning.code, text) for warning, text in _distinct(coverage)],
        [(None, caveat.strip()) for caveat in caveats],
        [(warning.code, text) for warning, text in _distinct(summed)],
        [(warning.code, text) for warning, text in _distinct(other)],
    ]
    shown: list[list[str]] = [[] for _ in sections]
    past: list[str | None] = []
    items = chars = 0
    for section, notes in zip(shown, sections, strict=True):
        for code, text in notes:
            if past or items + 1 > NOTE_ITEM_BUDGET or chars + len(text) > NOTE_CHAR_BUDGET:
                past.append(code)
                continue
            section.append(text)
            items += 1
            chars += len(text)
    return Notes(
        coverage=shown[0], caveats=shown[1], summed=shown[2], other=shown[3], rest=_rest_line(past)
    )


def _distinct(warnings: Sequence[WarningModel]) -> list[tuple[WarningModel, str]]:
    """Each distinct message of `warnings` with the first warning that carries it."""
    first: dict[str, WarningModel] = {}
    for warning in warnings:
        first.setdefault(warning.message, warning)
    return [(warning, message) for message, warning in first.items()]


def _rest_line(codes: Sequence[str | None]) -> str | None:
    """The line counting the notes past the budget, `codes` holding each one's warning
    code, `None` for a caveat: "And 14 more warnings.", "And 3 more warnings and 2 more
    caveats.". No vocabulary words a warning code as a noun, so the line counts them
    without naming their kinds."""
    caveats = sum(code is None for code in codes)
    counts = [
        f"{count} more {noun if count == 1 else noun + 's'}"
        for count, noun in ((len(codes) - caveats, "warning"), (caveats, "caveat"))
        if count
    ]
    return f"And {' and '.join(counts)}." if counts else None
