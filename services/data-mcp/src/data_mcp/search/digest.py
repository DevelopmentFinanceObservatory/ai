"""Renders a search answer's digest entries into the model-facing digest.

The entries have no wire model. A part that found nothing to offer ends with where to read what DFO
holds, the `sources` tool by default. A server that lists another call for it passes its sentence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from common.apis.held_back import HeldBack
from common.mcp.echoed_text import quoted_value
from common.mcp.refusal import detail_sentence
from common.mcp.search_gap import Gap
from common.reading.held_note import held_fact_line
from common.reading.lists import joined
from common.reading.periods import span_words, states_span
from common.reading.role_nouns import role_nouns

# The engine returns no more than this.
NEAREST_REAL_CAP = 2

# The route returns no more than this. The full list stays in the result's `_meta` answer.
CANDIDATE_CAP = 6

# A part offers its other units on its unit axis, as scope alternatives with ready edits.
CHOICE_AXIS_LEADS: dict[str, str] = {"what": "other counts"}

# For a server that lists the `sources` tool.
SOURCES_POINTER = "The `sources` tool lists what DFO holds and documents each dataset."

# An axis the table lacks reads by its name.
_FACET_AXIS_NOUNS: dict[str, str] = {
    "provenance": "source",
    "unit": "unit",
    "measurementMethod": "method",
}

# The column `role_nouns` reads the member noun of a flow side from.
_ROLE_COLUMNS: dict[str, str] = {
    "to": "financingRecipient",
    "destination": "financingRecipient",
    "recipient": "financingRecipient",
    "from": "financingProvider",
    "origin": "financingProvider",
    "donor": "financingProvider",
    "provider": "financingProvider",
}

# The digest renders the facet axis `provenance` as the tool's field name for it.
_AXIS_DISPLAY_NAMES: dict[str, str] = {"provenance": "source"}

type YearSpan = tuple[object, object]


@dataclass(frozen=True, slots=True)
class SourceCode:
    """`label` is that of the source the spec binds when that source issues the code."""

    code: str
    source: str | None = None


@dataclass(frozen=True, slots=True)
class MeasureEntry:
    """Names no member and no count."""

    label: str | None = None
    varies_by: tuple[str, ...] = ()
    source_codes: tuple[SourceCode, ...] = ()


@dataclass(frozen=True, slots=True)
class SpecSummary:
    """`served` is the coverage window ending at the newest complete year, set only for an exact
    coverage. `served_is_asked` says it equals the closed range the ask named. `withheld` is
    Search's sentence for leaving out the figures; a definite part has it among its warnings.
    `confidence` is `None` unless the match is loose.
    """

    spec_id: str
    sentence: str
    confidence: str | None
    served: YearSpan | None
    served_is_asked: bool
    has_data: bool
    measure: MeasureEntry
    withheld: str | None = None


@dataclass(frozen=True, slots=True)
class MeasureAlternative:
    """A sibling measure a definite part could answer with, on axis `what` (counts
    the flow another way) or `unit` (switches its prices)."""

    spec_id: str
    label: str
    axis: str


@dataclass(frozen=True, slots=True)
class MeasureChoiceEntry:
    """The measure Search elected, and the siblings it could answer with instead."""

    counted_as: str
    alternatives: tuple[MeasureAlternative, ...]
    measured_property: str | None = None


@dataclass(frozen=True, slots=True)
class ScopeOption:
    """Has the year spans a partial option covers."""

    label: str
    years: tuple[YearSpan, ...] = ()


@dataclass(frozen=True, slots=True)
class ScopeChoiceEntry:
    axis: str
    active_label: str
    others: tuple[ScopeOption, ...]


@dataclass(frozen=True, slots=True)
class DefiniteEntry:
    spec: SpecSummary
    measure_choice: MeasureChoiceEntry | None = None
    scope_choices: tuple[ScopeChoiceEntry, ...] = ()
    per_series_axes: tuple[str, ...] = ()
    held_back: tuple[HeldBack, ...] = ()


@dataclass(frozen=True, slots=True)
class CandidatesEntry:
    """`open_name` is the name in the question with several meanings, where the specs are those
    meanings.
    """

    specs: tuple[SpecSummary, ...]
    matched: int
    truncated: bool
    open_name: str | None = None


@dataclass(frozen=True, slots=True)
class EntityCandidate:
    """A place or party an ambiguous entity wording could mean."""

    label: str
    dcid: str


@dataclass(frozen=True, slots=True)
class AmbiguousEntity:
    """`more` counts the candidates past `CANDIDATE_CAP`."""

    text: str
    role: str | None
    candidates: tuple[EntityCandidate, ...]
    more: int = 0


@dataclass(frozen=True, slots=True)
class UnboundQualifier:
    """`no_vocabulary` says the data records no such distinction."""

    text: str
    no_vocabulary: bool


@dataclass(frozen=True, slots=True)
class NearbyEntry:
    """`other_measure` is set where the reading is of another variable than the one asked for."""

    spec: SpecSummary
    relaxed_axis: str | None
    other_measure: bool = False


@dataclass(frozen=True, slots=True)
class NamedEntity:
    """The flow side is `None` for a place."""

    label: str
    side: str | None


@dataclass(frozen=True, slots=True)
class FlaggedMatch:
    spec_id: str
    sentence: str | None
    entities: tuple[NamedEntity, ...]


@dataclass(frozen=True, slots=True)
class NoDataEntry:
    """`gap` is why the part has no series, and `near_series` what its sentence says of a series it
    names no dataset for.
    """

    message: str | None = None
    unresolved: bool = False
    reason: str | None = None
    unbound_qualifiers: tuple[UnboundQualifier, ...] = ()
    ambiguous_entities: tuple[AmbiguousEntity, ...] = ()
    checked: int = 0
    gap: Gap = Gap.UNKNOWN
    nearest: tuple[NearbyEntry, ...] = ()
    flagged: FlaggedMatch | None = None
    near_series: str | None = None


@dataclass(frozen=True, slots=True)
class UnsupportedEntry:
    code: str | None
    detail: str
    field: str | None


@dataclass(frozen=True, slots=True)
class UnknownEntry:
    status: object


type PartBody = DefiniteEntry | CandidatesEntry | NoDataEntry | UnsupportedEntry | UnknownEntry


@dataclass(frozen=True, slots=True)
class SourceAsked:
    text: str
    excluded: bool
    ref: str | None
    label: str | None


@dataclass(frozen=True, slots=True)
class WarningEntry:
    """`spec_id` is `None` for a warning about the part it sits on, or about no one spec."""

    message: str
    code: str | None
    spec_id: str | None


@dataclass(frozen=True, slots=True)
class DepartureEntry:
    code: str
    text: str


@dataclass(frozen=True, slots=True)
class PartEntry:
    variable_text: str | None
    body: PartBody
    sources: tuple[SourceAsked, ...] = ()
    departures: tuple[DepartureEntry, ...] = ()
    warnings: tuple[WarningEntry, ...] = ()
    discarded_places: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SkillEntry:
    skill_id: str


@dataclass(frozen=True, slots=True)
class DigestEntries:
    parts: tuple[PartEntry, ...]
    answered: str | None = None
    skills: tuple[SkillEntry, ...] = ()
    warnings: tuple[WarningEntry, ...] = ()


def render(entries: DigestEntries, *, sources_pointer: str = SOURCES_POINTER) -> str:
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


# A departure prints only when no warning the block prints discloses it. Mirrors the
# `FactsByWarning` tables dfo-apis keeps for `search.engine.departures.surviving_facts`.
_DISCLOSED_BY: Mapping[str, frozenset[str]] = {
    "measure_not_applied": frozenset({"query_qualifier_dropped"}),
    "breakdown_not_applied": frozenset({"query_qualifier_dropped"}),
    "direction_discarded": frozenset({"direction_discarded"}),
    "closest_match": frozenset({"elected_shape_no_data", "family_total_absent"}),
    "entity_unavailable": frozenset({"un_system_unavailable", "withheld_by_registry"}),
    "year_unavailable": frozenset({"date_coverage_partial", "deflator_missing_omitted"}),
}

_DIRECTION_DISCARDED = "direction_discarded"


def _unsupported_field_name(pointer: str) -> str | None:
    """From the pointer's `facets/<axis>` segment, unescaped per RFC 6901. A pointer without one
    names no field, so the raw pointer never reaches the sentence.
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
    """Each reads as the caller's wording, whether it was asked for or excluded, and what Search
    resolved it to. A wording Search could not resolve stands alone.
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


# What a menu of the meanings of one name says of who chooses.
ASK_WHICH = "Ask the user which one is meant before you read any of them."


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
    if entry.open_name:
        header = f"{entry.open_name} {ASK_WHICH} {header}"
    blocks = [_spec_summary(index + 1, spec) for index, spec in enumerate(entry.specs)]
    return "\n\n".join([header, *blocks])


# A gap with no row leaves open whether the indicators have data, so no count is given.
_NO_DATA_VERDICT = ("It has no data for this ask.", "None has data for this ask.")
_CHECKED_VERDICTS: dict[Gap, tuple[str, str]] = {
    Gap.NO_DATA: _NO_DATA_VERDICT,
    Gap.OTHER_MEASURE: _NO_DATA_VERDICT,
    Gap.MISSING_FIGURES: _NO_DATA_VERDICT,
    Gap.TERM_NOT_APPLIED: (
        "It does not match every term asked for.",
        "None matches every term asked for.",
    ),
}
# For a part where Search did not finish the read or the figures are left out.
_GAP_HEADERS: dict[Gap, str] = {
    Gap.TIMED_OUT: "Search ran out of time before it could answer this ask.",
    Gap.UNREAD: "Search resolved this ask but could not read all its data.",
    Gap.WITHHELD: "Search resolved this ask but its figures are withheld.",
}


def _render_no_data_part(entry: NoDataEntry, *, sources_pointer: str) -> str:
    """An ambiguous entity wording replaces Search's message, which names the candidates without the
    dcid a resend needs. Only Search's words say whether DFO holds the data.
    """
    entity_lines = _ambiguous_entity_lines(entry.ambiguous_entities)
    ambiguous = bool(entity_lines)
    sections: list[str] = []
    if not ambiguous:
        sections.append(_no_data_header(entry))
    sections.extend(entity_lines)
    if entry.near_series and entry.gap not in _GAP_HEADERS:
        sections.append(entry.near_series)
    checked = entry.checked
    if checked and (verdict := _CHECKED_VERDICTS.get(entry.gap)):
        one, none = verdict
        sections.append(
            f"Checked 1 matching indicator. {one}"
            if checked == 1
            else f"Checked {checked:,} matching indicators. {none}"
        )
    sections.extend(_nearest_real_line(nearby) for nearby in entry.nearest)
    if entry.flagged is not None:
        sections.append(_flagged_match_line(entry.flagged, reason=entry.reason))
        if entry.reason == "qualifier_not_bound":
            sections.extend(_unbound_qualifier_lines(entry.unbound_qualifiers))
    if not (entry.nearest or entry.flagged or ambiguous):
        sections.append(sources_pointer)
    return "\n\n".join(sections)


def _no_data_header(entry: NoDataEntry) -> str:
    """The digest's words where Search did not read, or does not give, all the data, since its
    `message` can say there is none.
    """
    if header := _GAP_HEADERS.get(entry.gap):
        return header
    if entry.message:
        return capitalised(entry.message)
    if entry.unresolved:
        return "Search could not resolve this ask."
    if entry.reason == "qualifier_not_bound" and entry.flagged:
        return _unapplied_phrase_header(entry.unbound_qualifiers)
    if entry.gap is Gap.UNKNOWN:
        return "Search could not answer this ask."
    return "Search resolved this ask but found no data."


def _unapplied_phrase_header(unbound_qualifiers: Sequence[UnboundQualifier]) -> str:
    """The data exists without the phrase, so the heading states a refusal to apply it."""
    texts = list(dict.fromkeys(q.text for q in unbound_qualifiers))
    quoted = [quoted_value(text) for text in texts]
    named = joined(quoted) if quoted else "every phrase of this ask"
    return (
        f"Search found matching data but could not apply {named} to it, so this part has no answer."
    )


def _ambiguous_entity_lines(groups: Sequence[AmbiguousEntity]) -> list[str]:
    """Each candidate's label and dcid, then how to settle it. Several groups are numbered, since
    two can share a wording ("aid from Congo to Congo" asks "Congo" for each end).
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
    """The noun for the side's members, or the caller's word where it names no flow side."""
    if not role:
        return None
    column = _ROLE_COLUMNS.get(role.lower())
    return role_nouns(column)[0] if column else role


def _render_unsupported_part(entry: UnsupportedEntry) -> str:
    # The engine writes `detail` as a fragment meant to continue a sentence.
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
    """The sentence names the places, sides, unit and source in the user's terms, so no line repeats
    them by dcid.
    """
    spec = entry.spec
    headline, confidence_line = _spec_lines(spec)
    lines = [headline, confidence_line] if confidence_line else [headline]
    if measure_line := _measure_line(spec.measure):
        lines.append(measure_line)
    if entry.measure_choice is not None:
        lines.append(_measure_choice_line(entry.measure_choice))
    lines.extend(_scope_choice_lines(entry.scope_choices, served=spec.served))
    if entry.per_series_axes:
        *others, last = map(_axis_noun, entry.per_series_axes)
        named = f"{', '.join(others)} or {last}" if others else last
        lines.append(f"{named.capitalize()} varies by series.")
    # How to include a run left out belongs to get_data's `scope.window`, so no line says it here.
    lines.extend(held_fact_line(run) for run in entry.held_back)
    return "\n".join(lines)


def _spec_summary(number: int, spec: SpecSummary) -> str:
    headline, confidence_line = _spec_lines(spec)
    details = (confidence_line, _measure_line(spec.measure), spec.withheld)
    lines = [f"{number}. {headline}", *(f"   {line}" for line in details if line)]
    return "\n".join(lines)


def _measure_line(entry: MeasureEntry) -> str | None:
    """Names no member indicator and no count. For example "Measure: gross disbursements · varies by
    sector, instrument, and modality."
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
    """For example "Counted as gross disbursements; other counts: net disbursements [spec_b]." """
    pieces = [f"Counted as {choice.counted_as}"]
    for axis, lead in CHOICE_AXIS_LEADS.items():
        named = [f"{a.label} [{a.spec_id}]" for a in choice.alternatives if a.axis == axis]
        if named:
            pieces.append(f"{lead}: {', '.join(named)}")
    return f"{'; '.join(pieces)}."


def _scope_choice_lines(
    choices: Sequence[ScopeChoiceEntry], *, served: YearSpan | None
) -> list[str]:
    """For example "Also published, in place of net disbursements, current USD: gross disbursements,
    current USD." A new search in words reaches an option, so the lines name no option id.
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
    """With the years it covers, when they are fewer than the data's and the label does not state
    them.
    """
    if not option.years or option.years == (served,):
        return option.label
    spans = [span_words(start, end) for start, end in option.years]
    if all(states_span(option.label, span) for span in spans):
        return option.label
    return f"{option.label} ({', '.join(spans)} only)"


def _axis_noun(axis: str) -> str:
    return _FACET_AXIS_NOUNS.get(axis, axis)


def _coverage_line(spec: SpecSummary) -> str:
    """The years print beside a `latest` or open ask, and beside a closed range only when they
    differ from it. Empty for a spec whose figures are withheld, unless its match is loose.
    """
    pieces = []
    if spec.confidence or not spec.withheld:
        pieces.append(f"Confidence {spec.confidence or 'unknown'}")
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
    if nearby.other_measure:
        lead = "Nearby, for another measure"
    elif nearby.relaxed_axis:
        lead = f"Nearby, with {nearby.relaxed_axis} relaxed"
    else:
        lead = "Nearby"
    line = f'{lead}: "{spec.sentence}"  [{spec.spec_id}]'
    return "\n".join(text for text in (line, _measure_line(spec.measure), spec.withheld) if text)


def _flagged_match_line(match: FlaggedMatch, *, reason: str | None) -> str:
    """`reason` is the part's: `role_incompatible` and `qualifier_not_bound` each have their words."""
    prefix = f"A same-variable match exists [{match.spec_id}]"
    if reason == "role_incompatible":
        return f"{prefix} but its declared roles cannot support this request."
    if reason == "qualifier_not_bound":
        line = f"{prefix} but does not satisfy every requested qualifier."
        return f'{line} It shows: "{match.sentence}"' if match.sentence else line
    return f"{prefix}."


def _unbound_qualifier_lines(unbound_qualifiers: Sequence[UnboundQualifier]) -> list[str]:
    lines = []
    for qualifier in unbound_qualifiers:
        if qualifier.no_vocabulary:
            lines.append(f"{quoted_value(qualifier.text)} is not a distinction this data records.")
        else:
            lines.append(
                f"{quoted_value(qualifier.text)} names a category the search could not apply."
            )
    return lines


def _skills_text(skills: Sequence[SkillEntry]) -> str | None:
    """Every guide by id, which equals its `name`."""
    if not skills:
        return None
    return "Methodology guides: " + ", ".join(skill.skill_id for skill in skills)


# A longer list is counted.
_NAMED_MOST = 8


def _warning_lines(
    warnings: Sequence[WarningEntry],
    *,
    own: str | None = None,
    discarded_places: Sequence[str] = (),
) -> list[str]:
    """One line per distinct message, led by the spec_ids it names. A message that names `own`, the
    spec of its block, or no spec prints bare. Search raises `direction_discarded` once per
    place, so those become one line.
    """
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
    """`None` for one warning, or when the places do not number one for each."""
    raised = {w.message for w in warnings if w.code == _DIRECTION_DISCARDED}
    if len(raised) < 2 or len(places) != len(raised):
        return None
    named = joined(places) if len(places) <= _NAMED_MOST else f"{len(places):,} places"
    return (
        f"{named} were each named with a direction; this reading reports each place as its "
        "own subject, so the directions were dropped."
    )


def _prefixed(message: str, spec_ids: Sequence[str]) -> str:
    if not spec_ids:
        return message
    if len(spec_ids) <= _NAMED_MOST:
        return f"[{', '.join(spec_ids)}] {message}"
    return f"For {len(spec_ids):,} definitions: {message}"


def capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]
