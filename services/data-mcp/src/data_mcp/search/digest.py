"""Renders the Search API's resolve-door response envelope into the model-facing digest.

The digest is built in two steps. `collect(envelope)` reads the envelope into
`DigestEntries`: small frozen records of what the digest shows, holding plain
strings, numbers and `common.apis.held_back.HeldBack` runs and no wire model, so
another reader of another answer shape can fill them too. `render(entries)` writes
those entries as text. `render_digest(envelope)` is `render(collect(envelope))`, the
public entry point: the digest corpus imports it to exercise rendering with no
network and no tool.

The envelope carries one part per variable asked, in query order. Each part
is shaped by its own status (`definite`/`candidates`/`no_data`/`unsupported`),
rendered as its own block. A part's departures, Search's own sentences, and
its own warnings render inside its block, a
refused part (`unsupported`, or `no_data` that never resolved the ask) limited
to warnings about the caller's own input. Beneath
every block come the skills the envelope attaches to its specs, then the
envelope's diagnostics warnings as a shared trailer. A part that found nothing to
offer ends with where to read
what DFO holds, the `sources` tool by default (`SOURCES_POINTER`); a server that
lists another call for it passes its own sentence. `render_answer(envelope)` is
its data-shaped twin: the identifiers, labels, statuses, skill ids and warnings
the digest names, as the small `structuredContent` a host may hand a model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from common.apis.held_back import HeldBack, held_back_of, served_window
from common.mcp.echoed_text import quoted_value, truncate_value
from common.mcp.refusal import detail_sentence
from common.reading.figures import unit_reading
from common.reading.held_note import held_fact_line, pertinent, reached_runs
from common.reading.lists import joined
from common.reading.periods import span_words, states_span
from common.reading.role_nouns import role_nouns

from data_mcp.search.answer import (
    CANDIDATE_CAP,
    CHOICE_AXIS_LEADS,
    NEAREST_REAL_CAP,
    ambiguous_entities,
    capitalised,
    dropped_scope_entries,
    measure,
    measure_choice,
    model_diagnostics_warnings,
    model_part_warnings,
    part_departures,
    scope_choices,
    shown_skill_ids,
)

# Where a part that found nothing says to read what DFO holds, on a server that lists `sources`.
SOURCES_POINTER = "The `sources` tool lists what DFO holds and documents each dataset."

# Up to three other values of a facet axis are named on a definite part's
# line for that axis; more read as a count.
_FACET_OPTIONS_CAP = 3

# The nouns a facet axis's values are called by, singular and plural, and the
# search field that names one, where there is one. An axis the table lacks
# reads by its own name.
_FACET_AXIS_NOUNS: dict[str, tuple[str, str, str | None]] = {
    "provenance": ("source", "sources", "sources"),
    "unit": ("unit", "units", "unit"),
    "measurementMethod": ("method", "methods", None),
}

# The column of the flow side a role word or sentence role names, which
# `common.reading.role_nouns.role_nouns` reads a member noun from.
_ROLE_COLUMNS: dict[str, str] = {
    "to": "financingRecipient",
    "destination": "financingRecipient",
    "recipient": "financingRecipient",
    "from": "financingProvider",
    "origin": "financingProvider",
    "donor": "financingProvider",
    "provider": "financingProvider",
}

# The sentence a no-data part that offers nothing opens its last section with,
# before the server's pointer to what DFO holds.
_NOTHING_HELD = "If no wording fits, tell the user DFO does not hold this."

# A skill's description is written to be matched against, so it renders on
# one line, cut at this many characters.
_SKILL_DESCRIPTION_CAP = 160

# `provenance` is the facet axis name; the digest renders it as `source`,
# matching the tool's own field name for the same concept, when naming the
# field behind an unsupported refusal.
_AXIS_DISPLAY_NAMES: dict[str, str] = {"provenance": "source"}

# A year span, `(start, end)`, each end a period label or `None` for an open end.
type YearSpan = tuple[object, object]


# Entries ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceCode:
    """A publisher code of the family a spec answers, with the label of the source
    the spec binds when that source issues it."""

    code: str
    source: str | None = None


@dataclass(frozen=True, slots=True)
class MeasureEntry:
    """What a spec measures: Search's measure label, the axes its members vary
    along, and the family's publisher codes. Names no member and no count."""

    label: str | None = None
    varies_by: tuple[str, ...] = ()
    source_codes: tuple[SourceCode, ...] = ()


@dataclass(frozen=True, slots=True)
class SpecSummary:
    """A spec the digest offers: its sentence and spec_id, confidence, the years its
    data covers, and what it measures.

    `served` is the coverage window ending at the newest complete year, set only
    for an exact coverage; `served_is_asked` says it equals the closed range the
    ask named, so the coverage line leaves it out.
    """

    spec_id: str
    sentence: str
    confidence: str | None
    served: YearSpan | None
    served_is_asked: bool
    has_data: bool
    measure: MeasureEntry


@dataclass(frozen=True, slots=True)
class MeasureAlternative:
    """A sibling measure a definite part could answer with, on axis `what` (counts
    the flow another way) or `unit` (switches its prices)."""

    spec_id: str
    label: str
    axis: str


@dataclass(frozen=True, slots=True)
class MeasureChoiceEntry:
    """The measure Search elected, with the measured property it names, and the siblings it
    could answer with instead."""

    counted_as: str
    alternatives: tuple[MeasureAlternative, ...]
    measured_property: str | None = None


@dataclass(frozen=True, slots=True)
class ScopeOption:
    """A scope option the caller could ask for instead, with the year spans a
    partial option covers."""

    label: str
    years: tuple[YearSpan, ...] = ()


@dataclass(frozen=True, slots=True)
class ScopeChoiceEntry:
    """A scope choice: the option in force and the others the caller could ask for."""

    axis: str
    active_label: str
    others: tuple[ScopeOption, ...]


@dataclass(frozen=True, slots=True)
class DroppedScopeEntry:
    """A scope entry the answer left out: the option asked for, the option served
    instead where the axis has a choice, and why in words."""

    requested_label: str
    served_label: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class FacetValue:
    """A facet value the read could be narrowed to, as its dcid and label."""

    dcid: str
    label: str | None


@dataclass(frozen=True, slots=True)
class FacetAxisEntry:
    """A facet axis whose observed values the read could be narrowed to.

    `values` excludes the elected value; `elected` says a value is elected;
    `truncated` says Search holds more values than it sent.
    """

    axis: str
    elected: bool
    values: tuple[FacetValue, ...]
    truncated: bool


@dataclass(frozen=True, slots=True)
class DefiniteEntry:
    """A definite part: its spec and the choices and notes its block shows."""

    spec: SpecSummary
    measure_choice: MeasureChoiceEntry | None = None
    scope_choices: tuple[ScopeChoiceEntry, ...] = ()
    dropped_scope: tuple[DroppedScopeEntry, ...] = ()
    per_series_axes: tuple[str, ...] = ()
    facet_options: tuple[FacetAxisEntry, ...] = ()
    held_back: tuple[HeldBack, ...] = ()


@dataclass(frozen=True, slots=True)
class CandidatesEntry:
    """A candidates part: the specs shown, how many matched, and whether Search held
    more than it sent."""

    specs: tuple[SpecSummary, ...]
    matched: int
    truncated: bool


@dataclass(frozen=True, slots=True)
class EntityCandidate:
    """A place or party an ambiguous entity wording could mean."""

    label: str
    dcid: str


@dataclass(frozen=True, slots=True)
class AmbiguousEntity:
    """An entity wording Search could not settle: its candidates, the count of those
    past `CANDIDATE_CAP` in `more`, and the caller's role word or sentence role."""

    text: str
    role: str | None
    candidates: tuple[EntityCandidate, ...]
    more: int = 0


@dataclass(frozen=True, slots=True)
class SourceCandidate:
    """A source an ambiguous source wording could mean, with its ref and kind."""

    label: str
    ref: str
    kind: str


@dataclass(frozen=True, slots=True)
class AmbiguousSource:
    """A source wording Search could not settle, with every source it could mean."""

    text: str
    candidates: tuple[SourceCandidate, ...]


@dataclass(frozen=True, slots=True)
class UnboundQualifier:
    """A phrase Search could not apply; `no_vocabulary` says the data records no such
    distinction."""

    text: str
    no_vocabulary: bool


@dataclass(frozen=True, slots=True)
class NearbyEntry:
    """A nearby reading that has data, with the axis Search relaxed to reach it."""

    spec: SpecSummary
    relaxed_axis: str | None


@dataclass(frozen=True, slots=True)
class NamedEntity:
    """An entity a flagged match resolved a name to, with its flow side (`origin`,
    `destination`) or `None` for a place."""

    label: str
    side: str | None


@dataclass(frozen=True, slots=True)
class FlaggedMatch:
    """The same-variable match a no-data part flagged, with its sentence and the
    labelled entities it resolved."""

    spec_id: str
    sentence: str | None
    entities: tuple[NamedEntity, ...]


@dataclass(frozen=True, slots=True)
class NoDataEntry:
    """A no-data part: Search's message or why it found nothing, the ambiguities to
    settle, the nearby readings and flagged match it offers, and how many matching
    indicators it checked."""

    message: str | None = None
    unresolved: bool = False
    reason: str | None = None
    gate: str | None = None
    unbound_qualifiers: tuple[UnboundQualifier, ...] = ()
    ambiguous_entities: tuple[AmbiguousEntity, ...] = ()
    ambiguous_sources: tuple[AmbiguousSource, ...] = ()
    checked: int = 0
    nearest: tuple[NearbyEntry, ...] = ()
    flagged: FlaggedMatch | None = None


@dataclass(frozen=True, slots=True)
class UnsupportedEntry:
    """An unsupported part: Search's refusal code and detail, and the tool field it
    names, where it names one."""

    code: str | None
    detail: str
    field: str | None


@dataclass(frozen=True, slots=True)
class UnknownEntry:
    """A part whose status the digest does not know."""

    status: object


type PartBody = DefiniteEntry | CandidatesEntry | NoDataEntry | UnsupportedEntry | UnknownEntry


@dataclass(frozen=True, slots=True)
class SourceAsked:
    """A source the part's ask named or excluded: the caller's wording and what
    Search resolved it to, a ref and its label, where it resolved one."""

    text: str
    excluded: bool
    ref: str | None
    label: str | None


@dataclass(frozen=True, slots=True)
class WarningEntry:
    """A warning a model reads, with its code and the spec_id it names: None for a warning
    about the part it sits on, or about no one spec."""

    message: str
    code: str | None
    spec_id: str | None


@dataclass(frozen=True, slots=True)
class DepartureEntry:
    """A departure the part prints: its code and Search's sentence."""

    code: str
    text: str


@dataclass(frozen=True, slots=True)
class PartEntry:
    """One part of the answer: the variable it asked, its body, the sources it named,
    the departures it prints, the warnings a model reads, and the places Search
    dropped a direction for."""

    variable_text: str | None
    body: PartBody
    sources: tuple[SourceAsked, ...] = ()
    departures: tuple[DepartureEntry, ...] = ()
    warnings: tuple[WarningEntry, ...] = ()
    discarded_places: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SkillEntry:
    """A skill a shown spec names, with its description."""

    skill_id: str
    description: str


@dataclass(frozen=True, slots=True)
class DigestEntries:
    """Everything the digest shows: the answered line, the parts in query order, the
    skills shown specs name, and the shared warnings trailer."""

    parts: tuple[PartEntry, ...]
    answered: str | None = None
    skills: tuple[SkillEntry, ...] = ()
    warnings: tuple[WarningEntry, ...] = ()


# Public entry points -----------------------------------------------------------------


def render_digest(
    envelope: Mapping[str, Any],
    *,
    sources_pointer: str = SOURCES_POINTER,
) -> str:
    """Render the resolve door's envelope into the model-facing digest:
    `render(collect(envelope))`.

    One block per entry in `envelope["parts"]`, in query order, each shaped
    by that part's own status: `definite`, `candidates`, `no_data`, and
    `unsupported` each get their own rendering. A definite block also names
    the values of each facet axis the read could be narrowed to
    (`_facet_options_lines`). Every spec_id the digest offers is
    followed by what it measures (`_measure_line`), which neither names nor
    counts a member indicator. A part with an unrecognised status renders too, naming itself,
    rather than discarding it behind a refusal. A single-part envelope renders that one
    block bare; an envelope of two or more parts labels each block by its
    `variable_text`. A definite block also names the measure Search elected
    and each sibling measure's own spec_id (`_measure_choice_line`).
    A mixed envelope leads with Search's "Answered 2 of 3 parts.", the text of
    its `sentence_plan` tokens of segment `coverage` (`_answered_line`); an
    envelope with none has no leading line. A part whose ask named
    sources ends its block with one line saying which it asked for and
    which it excluded (`_sources_line`). Each departure Search states on a
    part that did not refuse (`part_departures`) renders inside its block as
    Search's own sentence, verbatim, unless a warning the block prints
    discloses it (`_DISCLOSED_BY`). Each
    part's own warnings render after the departures, each only when a model reads
    it (`common.mcp.warning_audience`) and without the spec_id of the block it
    sits in, and a refused part (`_is_refusal`)
    limits its warnings to those about the caller's own input or the
    refusal. A `no_data` part that offers nothing nearby ends with
    `sources_pointer`. The skills the envelope's specs name render next, each with its
    id and description, most specific first, every one a shown spec names, so a
    model can load one with `get_skill`. The envelope's diagnostics warnings a
    model reads render as a shared trailer beneath everything, each with the spec_id
    it names. The digest surfaces summaries and metadata only;
    `resolved.observations` values never reach it, regardless of what an
    envelope happens to carry.
    """
    return render(collect(envelope), sources_pointer=sources_pointer)


def collect(envelope: Mapping[str, Any]) -> DigestEntries:
    """Read the resolve door's envelope into the entries the digest shows."""
    return DigestEntries(
        parts=tuple(_collect_part(part) for part in envelope.get("parts") or []),
        answered=_answered_line(envelope),
        skills=_collect_skills(envelope),
        warnings=_warning_entries(model_diagnostics_warnings(envelope)),
    )


def render(entries: DigestEntries, *, sources_pointer: str = SOURCES_POINTER) -> str:
    """Write the digest's entries as the model-facing text."""
    if not entries.parts:
        return "No parts were returned; the envelope could not be summarised."
    multi = len(entries.parts) > 1
    sections = [
        _render_part(index, part, multi=multi, sources_pointer=sources_pointer)
        for index, part in enumerate(entries.parts)
    ]
    if entries.answered:
        sections.insert(0, entries.answered)
    if skills := _skills_text(entries.skills):
        sections.append(skills)
    return "\n\n".join([*sections, *_warning_lines(entries.warnings)])


# Collecting --------------------------------------------------------------------------


def _collect_skills(envelope: Mapping[str, Any]) -> tuple[SkillEntry, ...]:
    """The skills a spec the digest shows names (`data_mcp.search.answer.shown_skill_ids`),
    the most specific skill of the first result first."""
    skills = envelope.get("skills") or {}
    return tuple(
        SkillEntry(skill_id, str(skills[skill_id].get("description") or ""))
        for skill_id in shown_skill_ids(envelope)
    )


def _answered_line(envelope: Mapping[str, Any]) -> str | None:
    """The text of the envelope sentence's `coverage` tokens, the "Answered N of M parts."
    the Search API opens a mixed resolution with, or None when it sends none."""
    plan = envelope.get("sentence_plan") or []
    text = "".join(token.get("text", "") for token in plan if token.get("segment") == "coverage")
    return text.strip() or None


# The warning codes that disclose each departure code Search raises beside a
# warning, mirroring the `FactsByWarning` tables dfo-apis keeps for
# `search.engine.departures.surviving_facts`: a departure prints only when no
# warning the block prints discloses it, so it reads once.
_DISCLOSED_BY: Mapping[str, frozenset[str]] = {
    "measure_not_applied": frozenset({"query_qualifier_dropped"}),
    "breakdown_not_applied": frozenset({"query_qualifier_dropped"}),
    "direction_discarded": frozenset({"direction_discarded"}),
    "closest_match": frozenset({"elected_shape_no_data", "family_total_absent"}),
    "entity_unavailable": frozenset({"un_system_unavailable", "withheld_by_registry"}),
    "year_unavailable": frozenset({"date_coverage_partial", "deflator_missing_omitted"}),
}

_DIRECTION_DISCARDED = "direction_discarded"


def _collect_part(part: Mapping[str, Any]) -> PartEntry:
    model_warnings = model_part_warnings(part)
    warned = {code for warning in model_warnings if (code := warning.get("code"))}
    departures = tuple(
        DepartureEntry(str(d["code"]), str(d["text"]))
        for d in part_departures(part)
        if not _DISCLOSED_BY.get(d["code"], frozenset()) & warned
    )
    discarded = tuple(
        str(d["asked"])
        for d in part.get("departures") or ()
        if d.get("code") == _DIRECTION_DISCARDED and d.get("asked")
    )
    text = part.get("variable_text")
    body = _collect_body(part)
    own = body.spec.spec_id if isinstance(body, DefiniteEntry) else None
    return PartEntry(
        variable_text=str(text) if text else None,
        body=body,
        sources=_collect_sources(part),
        departures=departures,
        warnings=_warning_entries(model_warnings, own=own),
        discarded_places=discarded,
    )


def _collect_body(part: Mapping[str, Any]) -> PartBody:
    status = part.get("status")
    if status == "definite":
        return _collect_definite(part.get("spec") or {})
    if status == "candidates":
        candidates = part.get("candidates") or {}
        specs = candidates.get("specs") or []
        return CandidatesEntry(
            specs=tuple(_spec_summary_of(spec) for spec in specs[:CANDIDATE_CAP]),
            matched=len(specs),
            # Search sets `truncated` when it held more matches than it sent, so their
            # count is unknown past the ones sent.
            truncated=bool(candidates.get("truncated")),
        )
    if status == "no_data":
        return _collect_no_data(part)
    if status == "unsupported":
        unsupported = part.get("unsupported") or {}
        code = unsupported.get("code")
        return UnsupportedEntry(
            code=str(code) if code else None,
            detail=unsupported.get("detail") or "",
            field=_unsupported_field_name(unsupported.get("pointer") or ""),
        )
    return UnknownEntry(status)


def _collect_sources(part: Mapping[str, Any]) -> tuple[SourceAsked, ...]:
    """The sources the part's ask named or excluded, read from its
    `restatement.sources`, each with the label the part's spec gives its ref."""
    sources = (part.get("restatement") or {}).get("sources") or []
    if not sources:
        return ()
    labels = _spec_ref_labels(part.get("spec") or {})
    entries = []
    for source in sources:
        ref = source.get("ref") or None
        entries.append(
            SourceAsked(
                text=str(source.get("text")),
                excluded=source.get("polarity") == "exclude",
                ref=str(ref) if ref else None,
                label=(labels.get(ref) or None) if ref else None,
            )
        )
    return tuple(entries)


def _spec_ref_labels(spec: Mapping[str, Any]) -> dict[str, str]:
    """The label of each ref the spec's facets and facet options name."""
    resolved = spec.get("resolved") or {}
    labels: dict[str, str] = {}
    for facet in (resolved.get("facets") or {}).values():
        if facet.get("ref") and facet.get("label"):
            labels[facet["ref"]] = facet["label"]
    for axis_options in resolved.get("facet_options") or []:
        for option in axis_options.get("options") or []:
            ref = (option.get("value") or {}).get("ref") or {}
            if ref.get("ref") and ref.get("label"):
                labels[ref["ref"]] = ref["label"]
    return labels


def _warning_entries(
    warnings: Sequence[Mapping[str, Any]], *, own: str | None = None
) -> tuple[WarningEntry, ...]:
    """The warnings as entries. A warning naming `own`, the spec of the definite part it sits
    on, concerns the part itself, as one naming no spec does, so it names none."""
    entries = []
    for warning in warnings:
        code = warning.get("code")
        spec_id = warning.get("spec_id")
        entries.append(
            WarningEntry(
                message=str(warning.get("message", "")),
                code=str(code) if code else None,
                spec_id=None if spec_id is None or spec_id == own else str(spec_id),
            )
        )
    return tuple(entries)


def _spec_summary_of(spec: Mapping[str, Any]) -> SpecSummary:
    """A spec's sentence, spec_id, confidence, served years and measure.

    The served years are the coverage window ending at the newest complete year
    where runs left out hold its last years (`common.apis.held_back.served_window`),
    read for an exact coverage only."""
    resolved = spec.get("resolved") or {}
    coverage = resolved.get("coverage") or {}
    confidence = resolved.get("confidence")
    served = _served_span(spec)
    requested = _requested_window(spec)
    asked = (
        served is not None
        and isinstance(requested, Mapping)
        and requested.get("kind") == "range"
        and (requested.get("start_year"), requested.get("end_year")) == served
    )
    return SpecSummary(
        spec_id=str(spec.get("spec_id", "")),
        sentence=str(resolved.get("rendered_sentence") or ""),
        confidence=str(confidence) if confidence else None,
        served=served,
        served_is_asked=asked,
        has_data=bool(coverage.get("has_data")),
        measure=_measure_entry(spec),
    )


def _measure_entry(spec: Mapping[str, Any]) -> MeasureEntry:
    """What `spec` measures (`data_mcp.search.answer.measure`), naming no member
    indicator and no count of them."""
    facts = measure(spec)
    return MeasureEntry(
        label=facts.get("measure"),
        varies_by=tuple(facts.get("varies_by") or ()),
        source_codes=tuple(
            SourceCode(code["code"], code.get("source")) for code in facts.get("source_codes") or ()
        ),
    )


def _served_span(spec: Mapping[str, Any]) -> YearSpan | None:
    """The years the coverage window serves, `(start, end)`, or `None` for a coverage
    that is not exact."""
    coverage = (spec.get("resolved") or {}).get("coverage") or {}
    window = coverage.get("window")
    if coverage.get("kind") != "exact" or not isinstance(window, Mapping):
        return None
    served = served_window(window, held_back_of(coverage))
    return served.get("start_year"), served.get("end_year")


def _measured_property(spec: Mapping[str, Any]) -> str | None:
    """The measured property of the spec's shape (`definition.identity.shape`)."""
    shape = ((spec.get("definition") or {}).get("identity") or {}).get("shape") or {}
    found = shape.get("measured_property")
    return str(found) if found else None


def _requested_window(spec: Mapping[str, Any]) -> object:
    """The identity's record of the years asked (`definition.identity.requested_window`)."""
    return ((spec.get("definition") or {}).get("identity") or {}).get("requested_window")


def _collect_definite(spec: Mapping[str, Any]) -> DefiniteEntry:
    resolved = spec.get("resolved") or {}
    choice = measure_choice(spec)
    coverage = resolved.get("coverage") or {}
    requested = _requested_window(spec)
    return DefiniteEntry(
        spec=_spec_summary_of(spec),
        measure_choice=MeasureChoiceEntry(
            counted_as=choice["counted_as"],
            alternatives=tuple(
                MeasureAlternative(a["spec_id"], a["label"], a["axis"])
                for a in choice["alternatives"]
            ),
            measured_property=_measured_property(spec),
        )
        if choice
        else None,
        scope_choices=tuple(
            ScopeChoiceEntry(
                axis=str(c["axis"]),
                active_label=str(c["active"]["label"]),
                others=tuple(
                    ScopeOption(
                        str(o["label"]),
                        tuple((span[0], span[1]) for span in o.get("years") or ()),
                    )
                    for o in c["other_options"]
                ),
            )
            for c in scope_choices(spec)
        ),
        dropped_scope=tuple(
            DroppedScopeEntry(
                requested_label=str(d["requested"]["label"]),
                served_label=str(d["served"]["label"]) if d["served"] else None,
                reason=str(d["reason"]),
            )
            for d in dropped_scope_entries(spec)
        ),
        per_series_axes=tuple(
            str(axis)
            for axis, facet in (resolved.get("facets") or {}).items()
            if isinstance(facet, Mapping) and facet.get("selection") == "per_series"
        ),
        facet_options=_collect_facet_options(resolved),
        held_back=tuple(run for run in reached_runs(coverage) if pertinent(run, requested)),
    )


def _collect_facet_options(resolved: Mapping[str, Any]) -> tuple[FacetAxisEntry, ...]:
    """Each facet axis whose observed values the read could be narrowed to, in wire
    order, holding the values other than the elected one.

    An axis observed with one value holds only the elected facet's own data (for a
    composite, its component table) and is left out, as is one whose only value is
    the elected one.
    """
    facets = resolved.get("facets") or {}
    entries: list[FacetAxisEntry] = []
    for axis_options in resolved.get("facet_options") or []:
        axis = str(axis_options.get("axis") or "")
        truncated = bool(axis_options.get("truncated"))
        values = [
            ref
            for option in axis_options.get("options") or []
            if isinstance(ref := (option.get("value") or {}).get("ref"), Mapping) and ref.get("ref")
        ]
        if len(values) < 2 and not truncated:
            continue
        elected = (facets.get(axis) or {}).get("ref")
        shown = tuple(
            FacetValue(str(ref["ref"]), str(ref.get("label") or "") or None)
            for ref in values
            if ref.get("ref") != elected
        )
        if shown:
            entries.append(FacetAxisEntry(axis, bool(elected), shown, truncated))
    return tuple(entries)


def _collect_no_data(part: Mapping[str, Any]) -> NoDataEntry:
    no_data = part.get("no_data") or {}
    message = no_data.get("message")
    reason = no_data.get("reason")
    gate = no_data.get("gate")
    flagged = no_data.get("flagged_match")
    return NoDataEntry(
        message=str(message) if message else None,
        unresolved=no_data.get("category") == "unresolved",
        reason=reason if isinstance(reason, str) else None,
        gate=str(gate) if gate else None,
        unbound_qualifiers=tuple(
            UnboundQualifier(str(q["text"]), q.get("disposition") == "no_vocabulary")
            for q in no_data.get("unbound_qualifiers") or []
            if q.get("text")
        ),
        ambiguous_entities=tuple(
            AmbiguousEntity(
                text=str(group["text"]),
                role=group["role"],
                candidates=tuple(
                    EntityCandidate(str(c["label"]), str(c["dcid"])) for c in group["candidates"]
                ),
                more=group.get("more") or 0,
            )
            for group in ambiguous_entities(part)
        ),
        ambiguous_sources=tuple(
            AmbiguousSource(
                text=str(group.get("text")),
                candidates=tuple(
                    SourceCandidate(str(c.get("label")), str(c.get("ref")), str(c.get("kind")))
                    for c in group.get("candidates") or []
                ),
            )
            for group in no_data.get("ambiguous_sources") or []
        ),
        checked=_checked_count(no_data),
        nearest=tuple(
            NearbyEntry(
                _spec_summary_of(spec),
                str(axis) if (axis := (spec.get("relaxation") or {}).get("axis")) else None,
            )
            for spec in (no_data.get("nearest_real") or [])[:NEAREST_REAL_CAP]
        ),
        flagged=_flagged_match(flagged) if flagged else None,
    )


def _checked_count(no_data: Mapping[str, Any]) -> int:
    """How many StatVars a no_data check confirmed and found empty (`elected_count`), naming none."""
    count = no_data.get("elected_count")
    return count if isinstance(count, int) and not isinstance(count, bool) else 0


def _flagged_match(spec: Mapping[str, Any]) -> FlaggedMatch:
    sentence = (spec.get("resolved") or {}).get("rendered_sentence")
    return FlaggedMatch(
        spec_id=str(spec.get("spec_id", "")),
        sentence=str(sentence) if sentence else None,
        entities=_named_entities(spec),
    )


# The other side of a flow, which a party named on the wrong side may sit on.
_OTHER_SIDE = {"origin": "destination", "destination": "origin"}


def _named_entities(spec: Mapping[str, Any]) -> tuple[NamedEntity, ...]:
    """The entities the flagged match resolved the ask's names to, each as its label
    and its flow side (`origin`, `destination`, or `None` for a place), in the order
    Search lists them. An entity with no label is left out, since its id means nothing
    to a model."""
    resolved = spec.get("resolved")
    entities = resolved.get("entities") if isinstance(resolved, Mapping) else None
    named: list[NamedEntity] = []
    for entity in entities if isinstance(entities, Sequence) else ():
        if not isinstance(entity, Mapping) or not entity.get("label"):
            continue
        role = entity.get("role")
        named.append(NamedEntity(str(entity["label"]), role if role in _OTHER_SIDE else None))
    return tuple(named)


def _unsupported_field_name(pointer: str) -> str | None:
    """The tool-facing field name behind an unsupported refusal's pointer, if any.

    The pointer into a refused facet contains a `facets/<axis>` segment,
    whichever section of the door's request shape it points into. The axis
    token is unescaped per RFC 6901 and mapped to the tool's own field name
    through `_AXIS_DISPLAY_NAMES`. A pointer with no `facets` segment, or
    whose axis token is empty (a trailing slash), names no field, so the raw
    pointer is never interpolated into the sentence.
    """
    if not pointer:
        return None
    tokens = [
        token.replace("~1", "/").replace("~0", "~") for token in pointer.lstrip("/").split("/")
    ]
    if "facets" not in tokens:
        return None
    axis_index = tokens.index("facets") + 1
    if axis_index >= len(tokens):
        return None
    axis = tokens[axis_index]
    if not axis:
        return None
    return _AXIS_DISPLAY_NAMES.get(axis, axis)


# Rendering ---------------------------------------------------------------------------


def _render_part(index: int, part: PartEntry, *, multi: bool, sources_pointer: str) -> str:
    body = part.body
    own: str | None = None
    if isinstance(body, DefiniteEntry):
        text = _spec_block(body)
        own = body.spec.spec_id or None
    elif isinstance(body, CandidatesEntry):
        text = _render_candidates_part(body)
    elif isinstance(body, NoDataEntry):
        text = _render_no_data_part(body, sources_pointer=sources_pointer)
    elif isinstance(body, UnsupportedEntry):
        text = _render_unsupported_part(body)
    else:
        text = f"Unrecognised part status {body.status!r}; this part could not be summarised."
    if part.sources:
        text = f"{text}\n{_sources_line(part.sources)}"
    if multi:
        text = f"{_part_label(index, part.variable_text)}\n{text}"
    warnings = _warning_lines(part.warnings, own=own, discarded_places=part.discarded_places)
    notes = [*(d.text for d in part.departures), *warnings]
    return "\n\n".join([text, *notes]) if notes else text


def _sources_line(sources: Sequence[SourceAsked]) -> str:
    """One line saying which sources the part's ask named or excluded, as Search read them.

    Each reads as the caller's wording, whether it was asked for or excluded, and
    what Search resolved it to: the ref, with the label when the part's spec names
    one. A wording Search could not resolve carries no ref, and renders as the
    wording alone. For example
    `Sources: asked for "IDS", read as World Bank International Debt Statistics (IDS) (provenance/WorldBankInternationalDebtStatistics) · excluded "CRS", read as provenance/OECDCreditorReportingSystem.`
    """
    return f"Sources: {' · '.join(_source_piece(source) for source in sources)}."


def _source_piece(source: SourceAsked) -> str:
    verb = "excluded" if source.excluded else "asked for"
    piece = f"{verb} {quoted_value(source.text)}"
    if not source.ref:
        return piece
    if source.label:
        return f"{piece}, read as {source.label} ({source.ref})"
    return f"{piece}, read as {source.ref}"


def _part_label(index: int, text: str | None) -> str:
    return f"Part {index + 1}: {quoted_value(text)}" if text else f"Part {index + 1}:"


def _render_candidates_part(entry: CandidatesEntry) -> str:
    shown, matched, truncated = len(entry.specs), entry.matched, entry.truncated
    if shown == 1 and not truncated and matched == 1:
        header = "1 definition matches. Pass its spec_id to get_data."
    elif shown == matched and not truncated:
        header = f"{shown} definitions match. Pass the chosen one's spec_id to get_data."
    else:
        count = f"More than {matched:,}" if truncated else f"{matched:,}"
        header = (
            f"{count} definitions match; the {shown} closest follow. Pass the chosen "
            "one's spec_id to get_data."
        )
    blocks = [_spec_summary(index + 1, spec) for index, spec in enumerate(entry.specs)]
    return "\n\n".join([header, *blocks])


def _render_no_data_part(entry: NoDataEntry, *, sources_pointer: str) -> str:
    """A `no_data` part's block.

    Search's own `message` explains the refusal where it sends one; with none, a
    header says whether Search could not read the ask or read it and found no
    data, or names the phrases it could not apply to a same-variable match. An
    ambiguous entity or source wording replaces both with lines naming each
    candidate (`_ambiguous_entity_lines`, `_ambiguous_source_lines`), since
    Search's message names them without the dcid a resend needs. A part that
    offers nothing, no nearby reading, no flagged match and no ambiguity, ends
    by saying DFO may not hold the data and where to read what it holds
    (`sources_pointer`).
    """
    entity_lines = _ambiguous_entity_lines(entry.ambiguous_entities)
    source_lines = _ambiguous_source_lines(entry.ambiguous_sources)
    ambiguous = bool(entity_lines or source_lines)
    sections: list[str] = []
    if not ambiguous:
        sections.append(_no_data_header(entry))
    sections.extend(entity_lines)
    sections.extend(source_lines)
    if checked := entry.checked:
        sections.append(
            "Checked 1 matching indicator. It has no data for this ask."
            if checked == 1
            else f"Checked {checked:,} matching indicators. None has data for this ask."
        )
    sections.extend(_nearest_real_line(nearby) for nearby in entry.nearest)
    if entry.flagged is not None:
        sections.append(_flagged_match_line(entry.flagged, reason=entry.reason, gate=entry.gate))
        if entry.reason == "qualifier_not_bound":
            sections.extend(_unbound_qualifier_lines(entry.unbound_qualifiers))
    if not (entry.nearest or entry.flagged or ambiguous):
        sections.append(f"{_NOTHING_HELD} {sources_pointer}")
    return "\n\n".join(sections)


def _no_data_header(entry: NoDataEntry) -> str:
    """Search's `message` for a `no_data` part, else a header naming no reason code."""
    if entry.message:
        return capitalised(entry.message)
    if entry.unresolved:
        return "Search could not resolve this ask."
    if entry.reason == "qualifier_not_bound" and entry.flagged:
        return _unapplied_phrase_header(entry.unbound_qualifiers)
    return "Search resolved this ask but found no data."


def _unapplied_phrase_header(unbound_qualifiers: Sequence[UnboundQualifier]) -> str:
    """The heading of a `qualifier_not_bound` part that flagged a same-variable match.

    The data exists without the phrase, so the heading states a refusal to
    apply it: the quoted phrases in query order without repeats, or "every
    phrase" when no entry carries text.
    """
    texts = list(dict.fromkeys(q.text for q in unbound_qualifiers))
    quoted = [quoted_value(text) for text in texts]
    named = joined(quoted) if quoted else "every phrase of this ask"
    return (
        f"Search found matching data but could not apply {named} to it, so this part has no answer."
    )


def _ambiguous_entity_lines(groups: Sequence[AmbiguousEntity]) -> list[str]:
    """One line per ambiguous entity wording (`data_mcp.search.answer.ambiguous_entities`),
    naming each candidate's label and dcid, then how to settle it. A wording with more
    candidates than `data_mcp.search.answer.CANDIDATE_CAP` is stated as their count,
    and the user is asked to name it more precisely.

    The role reads as the noun for the side's members ("recipient",
    `common.reading.role_nouns.role_nouns`), or as the caller's role word where
    it names no flow side. Several groups are numbered, since two can share a
    wording ("aid from Congo to Congo" asks "Congo" for each end).
    """
    if not groups:
        return []
    lines = []
    for index, group in enumerate(groups):
        role = _role_word(group.role)
        named = quoted_value(group.text) + (f" ({role})" if role else "")
        if len(groups) > 1:
            named = f"Entity {index + 1}, {named},"
        if group.more:
            count = len(group.candidates) + group.more
            lines.append(f"{named} could mean any of {count:,} places or parties.")
        else:
            pieces = [f"{c.label} ({c.dcid})" for c in group.candidates]
            lines.append(f"{named} could mean {joined(pieces, conjunction='or')}.")
    if any(not group.more for group in groups):
        which, entity = (
            ("which one they mean", "that entity")
            if len(groups) == 1
            else ("which one each entity means", "each entity")
        )
        lines.append(
            f"Ask the user {which}, then resend {entity} with the chosen dcid as `dcid`,"
            " keeping its `text` and `role`."
        )
    if any(group.more for group in groups):
        lines.append("Ask the user to name each counted one more precisely, then search again.")
    return lines


def _role_word(role: str | None) -> str | None:
    """An ambiguous entity's role as the noun for the side's members, or the
    caller's own role word where it names no flow side."""
    if not role:
        return None
    column = _ROLE_COLUMNS.get(role.lower())
    return role_nouns(column)[0] if column else role


def _ambiguous_source_lines(groups: Sequence[AmbiguousSource]) -> list[str]:
    """One line per ambiguous source wording, naming each source it could mean.

    Each candidate reads as its label, then its ref and kind (`provenance`,
    `dataset` or `source`), so a model can ask the user which one is meant. A wording
    with more candidates than `data_mcp.search.answer.CANDIDATE_CAP` is stated as their
    count, and the user is asked to name it more precisely.
    """
    lines = []
    for group in groups:
        if len(group.candidates) > CANDIDATE_CAP:
            lines.append(
                f"{quoted_value(group.text)} could mean any of {len(group.candidates):,} sources. "
                "Ask the user to name it more precisely, then search again."
            )
        else:
            shown = "; ".join(f"{c.label} ({c.ref}, {c.kind})" for c in group.candidates)
            lines.append(f"{quoted_value(group.text)} could mean: {shown}.")
    return lines


def _render_unsupported_part(entry: UnsupportedEntry) -> str:
    # The engine writes `detail` as a fragment meant to continue a sentence. The
    # digest gives it a sentence of its own.
    detail = detail_sentence(entry.detail)
    field = entry.field
    if field is None:
        return f"Not supported: {detail}".strip()
    step = (
        f"Drop `{field}` and retry."
        if entry.code == "facet_binding_unsupported"
        else f"Drop the field named `{field}` and retry."
    )
    return f"Not supported: the {field} field. {detail} {step}".strip()


def _spec_lines(spec: SpecSummary) -> tuple[str, str]:
    return f'"{spec.sentence}"  [{spec.spec_id}]', _coverage_line(spec)


def _spec_block(entry: DefiniteEntry) -> str:
    """A definite part's full block: sentence, spec_id, confidence and coverage, measure,
    measure choice, scope choices, dropped scope entries, the sources of a measure
    whose source varies by series, other facet values, held-back years.

    The headline's sentence names the places, sides, unit and source in the user's
    terms, so no line repeats them by dcid."""
    spec = entry.spec
    headline, confidence_line = _spec_lines(spec)
    lines = [headline, confidence_line]
    if measure_line := _measure_line(spec.measure):
        lines.append(measure_line)
    if entry.measure_choice is not None:
        lines.append(_measure_choice_line(entry.measure_choice))
    lines.extend(_scope_choice_lines(entry.scope_choices, served=spec.served))
    lines.extend(_dropped_scope_entry_lines(entry.dropped_scope))
    lines.extend(
        f"{_axis_nouns(axis)[0].capitalize()} varies by series." for axis in entry.per_series_axes
    )
    lines.extend(_facet_options_lines(entry.facet_options))
    # How to include a run left out belongs to get_data's `scope.window`, so no line
    # says it here.
    lines.extend(held_fact_line(run) for run in entry.held_back)
    return "\n".join(lines)


def _spec_summary(number: int, spec: SpecSummary) -> str:
    """A candidate's numbered block: sentence, spec_id, confidence, coverage, measure. Omits grounding refs."""
    headline, confidence_line = _spec_lines(spec)
    lines = [f"{number}. {headline}", f"   {confidence_line}"]
    if measure_line := _measure_line(spec.measure):
        lines.append(f"   {measure_line}")
    return "\n".join(lines)


def _measure_line(entry: MeasureEntry) -> str | None:
    """One line saying what a spec measures, naming no member indicator and no count
    of them.

    For example "Measure: gross disbursements · varies by sector, instrument, and
    modality." The family's publisher codes close the line, the source's label once
    before its codes, as "Source codes: World Bank IDS DT.TDS.DEGG.CD,
    DT.TDS.DEGG.KD". No line when Search states none of these.
    """
    pieces: list[str] = []
    if entry.label is not None:
        pieces.append(f"Measure: {entry.label}")
    if entry.varies_by:
        pieces.append(f"varies by {joined(entry.varies_by)}")
    if entry.source_codes:
        by_source: dict[str, list[str]] = {}
        for code in entry.source_codes:
            by_source.setdefault(code.source or "", []).append(code.code)
        named = (f"{source} {', '.join(codes)}".strip() for source, codes in by_source.items())
        pieces.append(f"Source codes: {', '.join(named)}")
    if not pieces:
        return None
    return f"{' · '.join(pieces)}."


def _measure_choice_line(choice: MeasureChoiceEntry) -> str:
    """One line naming the elected measure, then each sibling by its own spec_id.

    For example "Counted as gross disbursements; other counts: net
    disbursements [spec_b]; other prices: constant prices [spec_c]."
    """
    pieces = [f"Counted as {choice.counted_as}"]
    for axis, lead in CHOICE_AXIS_LEADS.items():
        named = [f"{a.label} [{a.spec_id}]" for a in choice.alternatives if a.axis == axis]
        if named:
            pieces.append(f"{lead}: {', '.join(named)}")
    return f"{'; '.join(pieces)}."


def _scope_choice_lines(
    choices: Sequence[ScopeChoiceEntry], *, served: YearSpan | None
) -> list[str]:
    """One line per scope choice with an option the caller could ask for instead,
    then one line saying how to read one.

    For example "Also published, in place of net disbursements, current USD: gross
    disbursements, current USD." An option covering only some years names them, as
    "(2011 to 2024 only)". A choice with no other option prints nothing. A new
    search in words reaches an option, so the lines name no option id.
    """
    lines = []
    for choice in choices:
        others = [_offered_label(option, served) for option in choice.others]
        if others:
            lines.append(f"Also published, in place of {choice.active_label}: {'; '.join(others)}.")
    if lines:
        lines.append("Search again naming an option above in `variable` to read it.")
    return lines


def _offered_label(option: ScopeOption, served: YearSpan | None) -> str:
    """The option's label, with the years it covers when they are fewer than the
    years the digest already states for the data and the label does not state them."""
    if not option.years or option.years == (served,):
        return option.label
    spans = [span_words(start, end) for start, end in option.years]
    if all(states_span(option.label, span) for span in spans):
        return option.label
    return f"{option.label} ({', '.join(spans)} only)"


def _dropped_scope_entry_lines(dropped: Sequence[DroppedScopeEntry]) -> list[str]:
    """One line per dropped scope entry: the option asked for, the option the answer
    covers instead, and why.

    For example "Not applied: asked for bilateral plus imputed multilateral aid. The
    answer covers bilateral flows only, because imputed multilateral aid covers only
    some years (2011 to 2024)."
    """
    lines = []
    for entry in dropped:
        asked = f"Not applied: asked for {entry.requested_label}"
        if entry.served_label is not None:
            lines.append(
                f"{asked}. The answer covers {entry.served_label}, because {entry.reason}."
            )
        else:
            lines.append(f"{asked}, because {entry.reason}.")
    return lines


def _facet_options_lines(axes: Sequence[FacetAxisEntry]) -> list[str]:
    """One line per facet axis whose observed values the read could be narrowed to.

    Where a facet is elected the line names the other values; where none is, the
    read draws on every value, and the line names them all. Up to
    `_FACET_OPTIONS_CAP` values are named with their label and dcid, closed once by
    the `scope.facets` shape get_data takes; more read as a count, with the search
    field that names one where there is one.
    """
    lines: list[str] = []
    shape_axis: str | None = None
    for entry in axes:
        shown = entry.values
        singular, plural, field = _axis_nouns(entry.axis)
        other = "other " if entry.elected else ""
        if len(shown) > _FACET_OPTIONS_CAP or entry.truncated:
            count = f"{len(shown)} or more" if entry.truncated else str(len(shown))
            pointer = f" Name one in search's `{field}` to get it." if field else ""
            lines.append(f"{count} {other}{plural} hold this measure.{pointer}")
            continue
        noun = plural if len(shown) > 1 else singular
        named = "; ".join(_facet_value_piece(entry.axis, value) for value in shown)
        lines.append(f"{(other + noun).capitalize()}: {named}.")
        shape_axis = shape_axis or entry.axis
    if shape_axis is not None:
        shape = f'{{"{shape_axis}": {{"ref": "<dcid>"}}}}'
        lines.append(f"get_data fetches one with scope.facets {shape}.")
    return lines


def _axis_nouns(axis: str) -> tuple[str, str, str | None]:
    return _FACET_AXIS_NOUNS.get(axis, (axis, axis, None))


def _facet_value_piece(axis: str, value: FacetValue) -> str:
    """A facet value as its label and dcid, or its dcid alone where it has no label; a
    unit reads in words (`common.reading.figures.unit_reading`)."""
    dcid = value.dcid
    label = (value.label or "").rstrip(".") or None
    if axis == "unit":
        label = unit_reading(dcid, label=label).label or label
    return f"{label} ({dcid})" if label and label != dcid else dcid


def _coverage_line(spec: SpecSummary) -> str:
    """ "Confidence {band}", then the years the data covers where they differ from the
    years asked, then "no data" where Search found none.

    The years are the served window in words (`common.reading.periods.span_words`).
    They print beside a `latest` or open ask, and beside a closed range only when they
    differ from it."""
    pieces = [f"Confidence {spec.confidence or 'unknown'}"]
    if spec.served is not None and not spec.served_is_asked:
        start, end = spec.served
        if span := span_words(start, end):
            closed = isinstance(start, int) and isinstance(end, int)
            pieces.append(f"data for {span}" if closed else f"data {span}")
    if not spec.has_data:
        pieces.append("no data")
    return " · ".join(pieces)


def _nearest_real_line(nearby: NearbyEntry) -> str:
    spec = nearby.spec
    lead = f"Nearby, with {nearby.relaxed_axis} relaxed" if nearby.relaxed_axis else "Nearby"
    line = f'{lead}: "{spec.sentence}"  [{spec.spec_id}]'
    measure_line = _measure_line(spec.measure)
    return f"{line}\n{measure_line}" if measure_line else line


# What each `NoData.gate` code dfo-apis sends says of the flagged match, and what the
# model can change, in words: the code itself means nothing to a model. The codes are
# dfo-apis' gate vocabulary (`search.engine.codes`).
_GATE_SENTENCES = {
    "no_member_has_data_at_place": (
        "but it has no data for the places, providers or recipients this ask names. Check "
        "the role each name plays first, such as a provider named as a recipient, then "
        "search again without them or name others."
    ),
    "no_member_asserts_bound_properties": (
        "but none of its series records the detail this ask names, such as a sector or a "
        "type of flow. Search again without that detail, or name another."
    ),
    "only_alternate_has_data": (
        "but it has no data for this ask; only a different indicator does. Search again "
        "naming another indicator."
    ),
}
# What a gate code outside `_GATE_SENTENCES` says, so a new code still reads in words.
_UNKNOWN_GATE_SENTENCE = (
    "but its data did not pass a check for this ask. Search again with a different place, "
    "period or indicator."
)


# The gate that fires when the match has no data where the ask's named entities sit:
# a place, or a party on the side of the flow the ask put it.
_PLACE_GATE = "no_member_has_data_at_place"


def _place_gate_sentence(match: FlaggedMatch) -> str:
    """What the place gate says of the flagged match: the entities it has no data for,
    each with the side of the flow it was read on, and, where one sits on a side, the
    same name on the other side as the role to check: "but it has no data for France
    as a recipient. Check the role each name plays, such as France as a provider, or
    search without it." A match that names no labelled entity reads the generic
    sentence."""
    named = [(truncate_value(entity.label), entity.side) for entity in match.entities]
    if not named:
        return _GATE_SENTENCES[_PLACE_GATE]
    texts = [f"{label} as a {role_nouns(side)[0]}" if side else label for label, side in named]
    pronoun = "it" if len(named) == 1 else "them"
    head = f"but it has no data for {joined(texts)}."
    sided = next(((label, side) for label, side in named if side), None)
    if sided is None:
        return f"{head} Search again without {pronoun}, or name another place."
    label, side = sided
    other = role_nouns(_OTHER_SIDE[side])[0]
    return (
        f"{head} Check the role each name plays, such as {label} as a {other}, or search "
        f"without {pronoun}."
    )


def _flagged_match_line(match: FlaggedMatch, *, reason: str | None, gate: str | None) -> str:
    """One line naming the elected variable a no_data outcome flagged as its nearest match.

    `gate` and `reason` come from the outer `no_data` object: the flagged match is
    a plain Spec with no gate of its own. `role_incompatible` and
    `qualifier_not_bound` each carry their own wording and no gate (the refusal
    fires before an availability verdict); every other reason that flags a match
    fires because a quality gate rejected it, so the gate's sentence
    (`_GATE_SENTENCES`) only renders when `gate` is set, and an unknown gate reads
    `_UNKNOWN_GATE_SENTENCE`. The place gate names the entities the match resolved
    and the role to check (`_place_gate_sentence`).
    """
    prefix = f"A same-variable match exists [{match.spec_id}]"
    if reason == "role_incompatible":
        return f"{prefix} but its declared roles cannot support this request."
    if reason == "qualifier_not_bound":
        line = f"{prefix} but does not satisfy every requested qualifier."
        return f'{line} It shows: "{match.sentence}"' if match.sentence else line
    if gate == _PLACE_GATE:
        return f"{prefix} {_place_gate_sentence(match)}"
    if gate:
        return f"{prefix} {_GATE_SENTENCES.get(gate, _UNKNOWN_GATE_SENTENCE)}"
    return f"{prefix}."


def _unbound_qualifier_lines(unbound_qualifiers: Sequence[UnboundQualifier]) -> list[str]:
    """Explain each unapplied qualifier by its disposition, in query order."""
    lines = []
    for qualifier in unbound_qualifiers:
        if qualifier.no_vocabulary:
            lines.append(f"{quoted_value(qualifier.text)} is not a distinction this data records.")
        else:
            lines.append(
                f"{quoted_value(qualifier.text)} names a category the search could not apply."
            )
    return lines


def _skills_section(envelope: Mapping[str, Any]) -> str | None:
    """The skills section of `envelope`'s digest, or `None` when a shown spec names no
    skill."""
    return _skills_text(_collect_skills(envelope))


def _skills_text(skills: Sequence[SkillEntry]) -> str | None:
    """The skills the specs the digest shows name, one line each, every one of them, or
    `None` for no skill."""
    if not skills:
        return None
    lines = [
        "Skills for these results; load the relevant ones with `get_skill` (argument"
        " `skill_id`) alongside `get_data`, so you have more context before formulating your reply:"
    ]
    lines.extend(_skill_line(skill) for skill in skills)
    return "\n".join(lines)


def _skill_line(skill: SkillEntry) -> str:
    """`- id: description`. A skill's `name` equals its id, so the id alone names it."""
    description = " ".join(skill.description.split())
    if len(description) > _SKILL_DESCRIPTION_CAP:
        description = description[: _SKILL_DESCRIPTION_CAP - 1].rstrip() + "…"
    return f"- {skill.skill_id}: {description}" if description else f"- {skill.skill_id}"


# A list of at most this many names is printed whole; a longer one is counted.
_NAMED_MOST = 8


def _warning_lines(
    warnings: Sequence[WarningEntry],
    *,
    own: str | None = None,
    discarded_places: Sequence[str] = (),
) -> list[str]:
    """One line per distinct warning message, in first-seen order, prefixed by the
    spec_ids it names, whole up to `_NAMED_MOST`, else counted. A message any copy of
    which names `own`, the spec of the block it renders in, or no spec at all concerns
    the block itself, so it prints bare. Search raises `direction_discarded` once per place,
    so its warnings become one line naming the places Search dropped a direction for
    (`discarded_places`); without a place for each, they print as sent."""
    specs: dict[str, dict[str, None]] = {}
    bare: set[str] = set()
    for warning in warnings:
        named = specs.setdefault(warning.message, {})
        if warning.spec_id is None or warning.spec_id == own:
            bare.add(warning.message)
        else:
            named.setdefault(warning.spec_id, None)
    discarded = _discarded_line(warnings, discarded_places)
    lines: list[str] = []
    for warning in warnings:
        message = warning.message
        if message not in specs:
            continue
        if discarded is not None and warning.code == _DIRECTION_DISCARDED:
            lines.append(discarded)
            discarded = ""
            specs.pop(message)
            continue
        named = list(specs.pop(message))
        shown = capitalised(message)
        lines.append(shown if message in bare else _prefixed(shown, named))
    return [line for line in lines if line]


def _discarded_line(warnings: Sequence[WarningEntry], places: Sequence[str]) -> str | None:
    """The one line standing for several `direction_discarded` warnings: the places named
    whole up to `_NAMED_MOST`, else counted. `None` for one warning, or when the
    places do not number one for each."""
    raised = {w.message for w in warnings if w.code == _DIRECTION_DISCARDED}
    if len(raised) < 2 or len(places) != len(raised):
        return None
    named = joined(places) if len(places) <= _NAMED_MOST else f"{len(places):,} places"
    return (
        f"{named} were each named with a direction; this reading reports each place as its "
        "own subject, so the directions were dropped."
    )


def _prefixed(message: str, spec_ids: Sequence[str]) -> str:
    """`message` led by the spec_ids it concerns: whole up to `_NAMED_MOST`, else counted."""
    if not spec_ids:
        return message
    if len(spec_ids) <= _NAMED_MOST:
        return f"[{', '.join(spec_ids)}] {message}"
    return f"For {len(spec_ids):,} definitions: {message}"
