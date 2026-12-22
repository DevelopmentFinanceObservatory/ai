"""Renders the Search API's resolve-door response envelope into the model-facing digest.

The envelope carries one part per variable asked, in query order. Each part
is shaped by its own status (`definite`/`candidates`/`no_data`/`unsupported`),
rendered as its own block. A part's departures, Search's own sentences, and
its own warnings render inside its block, a
refused part (`unsupported`, or `no_data` that never resolved the ask) limited
to warnings about the caller's own input. Beneath
every block come the skills the envelope attaches to its specs, then the
envelope's diagnostics warnings as a shared trailer. `render_digest(envelope)`
is the public entry point: the digest corpus imports it to exercise rendering with no
network and no tool. A part that found nothing to offer ends with where to read
what DFO holds, the `sources` tool by default (`SOURCES_POINTER`); a server that
lists another call for it passes its own sentence. `render_answer(envelope)` is
its data-shaped twin: the identifiers, labels, statuses, skill ids and warnings
the digest names, as the small `structuredContent` a host may hand a model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from common.apis.held_back import held_back_of, served_window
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

# The sentences a no-data part that offers nothing may open its last section with,
# before the server's pointer to what DFO holds, and the reasons that allow each.
# Any other reason, and a new one, gets the pointer alone.
_NOTHING_HELD = "If no wording fits, tell the user DFO does not hold this."
_NOTHING_HELD_REASONS = frozenset(
    {"variable_not_resolved", "no_observations", "no_matching_slice", "binding_mismatch"}
)
_NOT_IN_SOURCE = "Not in the asked source; another may have it. Search again without the source."
_NOT_IN_SOURCE_REASONS = _NOTHING_HELD_REASONS | {"qualifier_not_bound"}

# A skill's description is written to be matched against, so it renders on
# one line, cut at this many characters.
_SKILL_DESCRIPTION_CAP = 160

# `provenance` is the facet axis name; the digest renders it as `source`,
# matching the tool's own field name for the same concept, when naming the
# field behind an unsupported refusal.
_AXIS_DISPLAY_NAMES: dict[str, str] = {"provenance": "source"}


def render_digest(
    envelope: Mapping[str, Any],
    *,
    sources_pointer: str = SOURCES_POINTER,
) -> str:
    """Render the resolve door's envelope into the model-facing digest.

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
    parts = envelope.get("parts") or []
    if not parts:
        return "No parts were returned; the envelope could not be summarised."
    multi = len(parts) > 1
    blocks = [
        _render_part(index, part, multi=multi, sources_pointer=sources_pointer)
        for index, part in enumerate(parts)
    ]
    sections = list(blocks)
    if answered := _answered_line(envelope):
        sections.insert(0, answered)
    skills = _skills_section(envelope)
    if skills is not None:
        sections.append(skills)
    trailer = _warning_lines(model_diagnostics_warnings(envelope))
    return "\n\n".join([*sections, *trailer]) if trailer else "\n\n".join(sections)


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


def _render_part(index: int, part: Mapping[str, Any], *, multi: bool, sources_pointer: str) -> str:
    status = part.get("status")
    if status == "no_data":
        body = _render_no_data_part(part, sources_pointer=sources_pointer)
    elif (renderer := _PART_RENDERERS.get(status)) is not None:
        body = renderer(part)
    else:
        body = _render_unknown_part(status)
    if sources := _sources_line(part):
        body = f"{body}\n{sources}"
    if multi:
        body = f"{_part_label(index, part)}\n{body}"
    own = (part.get("spec") or {}).get("spec_id") if status == "definite" else None
    model_warnings = model_part_warnings(part)
    warnings = _warning_lines(model_warnings, own=own, departures=part.get("departures") or ())
    warned = {code for warning in model_warnings if (code := warning.get("code"))}
    departures = [
        d["text"]
        for d in part_departures(part)
        if not _DISCLOSED_BY.get(d["code"], frozenset()) & warned
    ]
    notes = [*departures, *warnings]
    return "\n\n".join([body, *notes]) if notes else body


def _sources_line(part: Mapping[str, Any]) -> str | None:
    """One line saying which sources the part's ask named or excluded, as Search read them.

    Read from the part's `restatement.sources`, so only sources the caller
    asked about appear. Each reads as the caller's wording, whether it was
    asked for or excluded, and what Search resolved it to: the ref, with the
    label when the part's spec names one. A wording Search could not resolve
    carries no ref, and renders as the wording alone. For example
    `Sources: asked for "IDS", read as World Bank International Debt Statistics (IDS) (provenance/WorldBankInternationalDebtStatistics) · excluded "CRS", read as provenance/OECDCreditorReportingSystem.`
    No line when the part named no source.
    """
    sources = (part.get("restatement") or {}).get("sources") or []
    if not sources:
        return None
    labels = _spec_ref_labels(part.get("spec") or {})
    pieces = [_source_piece(source, labels) for source in sources]
    return f"Sources: {' · '.join(pieces)}."


def _source_piece(source: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    verb = "excluded" if source.get("polarity") == "exclude" else "asked for"
    piece = f"{verb} {quoted_value(str(source.get('text')))}"
    ref = source.get("ref")
    if not ref:
        return piece
    label = labels.get(ref)
    return f"{piece}, read as {label} ({ref})" if label else f"{piece}, read as {ref}"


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


def _part_label(index: int, part: Mapping[str, Any]) -> str:
    text = part.get("variable_text")
    return f"Part {index + 1}: {quoted_value(str(text))}" if text else f"Part {index + 1}:"


def _render_unknown_part(status: Any) -> str:
    return f"Unrecognised part status {status!r}; this part could not be summarised."


def _render_definite_part(part: Mapping[str, Any]) -> str:
    return _spec_block(part.get("spec") or {})


def _render_candidates_part(part: Mapping[str, Any]) -> str:
    candidates = part.get("candidates") or {}
    specs = candidates.get("specs") or []
    shown = specs[:CANDIDATE_CAP]
    # Search sets `truncated` when it held more matches than it sent, so their count
    # is unknown past the ones sent.
    truncated = bool(candidates.get("truncated"))
    if len(shown) == 1 and not truncated and len(specs) == 1:
        header = "1 definition matches. Pass its spec_id to get_data."
    elif len(shown) == len(specs) and not truncated:
        header = f"{len(shown)} definitions match. Pass the chosen one's spec_id to get_data."
    else:
        matched = f"More than {len(specs):,}" if truncated else f"{len(specs):,}"
        header = (
            f"{matched} definitions match; the {len(shown)} closest follow. Pass the chosen "
            "one's spec_id to get_data."
        )
    blocks = [_spec_summary(index + 1, spec) for index, spec in enumerate(shown)]
    return "\n\n".join([header, *blocks])


def _render_no_data_part(part: Mapping[str, Any], *, sources_pointer: str) -> str:
    """A `no_data` part's block.

    Search's own `message` explains the refusal where it sends one; with none, a
    header says whether Search could not read the ask or read it and found no
    data, or names the phrases it could not apply to a same-variable match. An
    ambiguous entity or source wording replaces both with lines naming each
    candidate (`_ambiguous_entity_lines`, `_ambiguous_source_lines`), since
    Search's message names them without the dcid a resend needs. A part that
    offers nothing, no nearby reading, no flagged match and no ambiguity, ends
    by saying where to read what DFO holds (`sources_pointer`), led where the
    reason allows by what was not found (`_exit_sentence`).
    """
    no_data = part.get("no_data") or {}
    reason = no_data.get("reason")
    unbound_qualifiers = no_data.get("unbound_qualifiers") or []
    entity_lines = _ambiguous_entity_lines(part)
    source_lines = _ambiguous_source_lines(no_data.get("ambiguous_sources") or [])
    ambiguous = bool(entity_lines or source_lines)
    unread = _unread_clause(part)
    sections: list[str] = []
    if not ambiguous:
        sections.append(_no_data_header(no_data, unread=unread is not None))
    sections.extend(entity_lines)
    sections.extend(source_lines)
    checked = _checked_count(no_data)
    if checked and not unread:
        # An unapplied term leaves the indicators' data unread for this ask.
        one, none = (
            ("It does not match every term asked for.", "None matches every term asked for.")
            if reason == "qualifier_not_bound"
            else ("It has no data for this ask.", "None has data for this ask.")
        )
        sections.append(
            f"Checked 1 matching indicator. {one}"
            if checked == 1
            else f"Checked {checked:,} matching indicators. {none}"
        )
    nearest_real = (no_data.get("nearest_real") or [])[:NEAREST_REAL_CAP]
    sections.extend(_nearest_real_line(spec) for spec in nearest_real)
    flagged_match = no_data.get("flagged_match")
    if flagged_match:
        sections.append(_flagged_match_line(flagged_match, part, unread=unread))
        if reason == "qualifier_not_bound":
            sections.extend(_unbound_qualifier_lines(unbound_qualifiers))
    if not (nearest_real or flagged_match or ambiguous):
        lead = _exit_sentence(part)
        sections.append(f"{lead} {sources_pointer}" if lead else sources_pointer)
    return "\n\n".join(sections)


def _asked_sources(part: Mapping[str, Any]) -> list[str]:
    """The wording of each source the part's ask named to read from."""
    sources = (part.get("restatement") or {}).get("sources") or []
    return [
        truncate_value(str(source["text"]))
        for source in sources
        if source.get("polarity") != "exclude" and source.get("text")
    ]


def _unread_clause(part: Mapping[str, Any]) -> str | None:
    """What a no-data part may say in place of "no data" where Search did not read
    everything asked for, or None where it did."""
    codes = {warning.get("code") for warning in part.get("warnings") or []}
    if "un_system_unavailable" in codes:
        who = joined(_asked_sources(part)) or "the UN System"
        return f"but {who} could not be read in full."
    if "withheld_by_registry" in codes:
        return "but data held by a source DFO does not admit was not read."
    return None


def _outside_the_years(part: Mapping[str, Any]) -> bool:
    """Whether the series has data only outside the years asked, which the part's
    `year_unavailable` departure states."""
    return any(d.get("code") == "year_unavailable" for d in part.get("departures") or [])


def _exit_sentence(part: Mapping[str, Any]) -> str | None:
    """What a no-data part that offers nothing may say was not found.

    None where the reason does not show an absence, something asked for was not read
    or falls outside the years asked, or the ask excluded a source and named none."""
    reason = (part.get("no_data") or {}).get("reason")
    if _unread_clause(part) or _outside_the_years(part):
        return None
    if _asked_sources(part):
        return _NOT_IN_SOURCE if reason in _NOT_IN_SOURCE_REASONS else None
    if (part.get("restatement") or {}).get("sources"):
        return None
    return _NOTHING_HELD if reason in _NOTHING_HELD_REASONS else None


def _no_data_header(no_data: Mapping[str, Any], *, unread: bool) -> str:
    """Search's `message` for a `no_data` part, else a header naming no reason code."""
    if message := no_data.get("message"):
        return capitalised(str(message))
    if no_data.get("category") == "unresolved":
        return "Search could not resolve this ask."
    if no_data.get("reason") == "qualifier_not_bound" and no_data.get("flagged_match"):
        return _unapplied_phrase_header(no_data.get("unbound_qualifiers") or [])
    if unread:
        return "Search resolved this ask but could not read all its data."
    return "Search resolved this ask but found no data."


def _unapplied_phrase_header(unbound_qualifiers: Sequence[Mapping[str, Any]]) -> str:
    """The heading of a `qualifier_not_bound` part that flagged a same-variable match.

    The data exists without the phrase, so the heading states a refusal to
    apply it: the quoted phrases in query order without repeats, or "every
    phrase" when no entry carries text.
    """
    texts = list(dict.fromkeys(str(q["text"]) for q in unbound_qualifiers if q.get("text")))
    quoted = [quoted_value(text) for text in texts]
    named = joined(quoted) if quoted else "every phrase of this ask"
    return (
        f"Search found matching data but could not apply {named} to it, so this part has no answer."
    )


def _ambiguous_entity_lines(part: Mapping[str, Any]) -> list[str]:
    """One line per ambiguous entity wording (`data_mcp.search.answer.ambiguous_entities`),
    naming each candidate's label and dcid, then how to settle it. A wording with more
    candidates than `data_mcp.search.answer.CANDIDATE_CAP` is stated as their count,
    and the user is asked to name it more precisely.

    The role reads as the noun for the side's members ("recipient",
    `common.reading.role_nouns.role_nouns`), or as the caller's role word where
    it names no flow side. Several groups are numbered, since two can share a
    wording ("aid from Congo to Congo" asks "Congo" for each end).
    """
    groups = ambiguous_entities(part)
    if not groups:
        return []
    lines = []
    for index, group in enumerate(groups):
        role = _role_word(group["role"])
        named = quoted_value(str(group["text"])) + (f" ({role})" if role else "")
        if len(groups) > 1:
            named = f"Entity {index + 1}, {named},"
        if more := group.get("more"):
            count = len(group["candidates"]) + more
            lines.append(f"{named} could mean any of {count:,} places or parties.")
        else:
            pieces = [f"{c['label']} ({c['dcid']})" for c in group["candidates"]]
            lines.append(f"{named} could mean {joined(pieces, conjunction='or')}.")
    if any(not group.get("more") for group in groups):
        which, entity = (
            ("which one they mean", "that entity")
            if len(groups) == 1
            else ("which one each entity means", "each entity")
        )
        lines.append(
            f"Ask the user {which}, then resend {entity} with the chosen dcid as `dcid`,"
            " keeping its `text` and `role`."
        )
    if any(group.get("more") for group in groups):
        lines.append("Ask the user to name each counted one more precisely, then search again.")
    return lines


def _role_word(role: str | None) -> str | None:
    """An ambiguous entity's role as the noun for the side's members, or the
    caller's own role word where it names no flow side."""
    if not role:
        return None
    column = _ROLE_COLUMNS.get(role.lower())
    return role_nouns(column)[0] if column else role


def _ambiguous_source_lines(groups: Sequence[Mapping[str, Any]]) -> list[str]:
    """One line per ambiguous source wording, naming each source it could mean.

    Each candidate reads as its label, then its ref and kind (`provenance`,
    `dataset` or `source`), so a model can ask the user which one is meant. A wording
    with more candidates than `data_mcp.search.answer.CANDIDATE_CAP` is stated as their
    count, and the user is asked to name it more precisely.
    """
    lines = []
    for group in groups:
        candidates = group.get("candidates") or []
        text = group.get("text")
        if len(candidates) > CANDIDATE_CAP:
            lines.append(
                f"{quoted_value(str(text))} could mean any of {len(candidates):,} sources. "
                "Ask the user to name it more precisely, then search again."
            )
        else:
            shown = "; ".join(_source_piece_of(candidate) for candidate in candidates)
            lines.append(f"{quoted_value(str(text))} could mean: {shown}.")
    return lines


def _source_piece_of(candidate: Mapping[str, Any]) -> str:
    return f"{candidate.get('label')} ({candidate.get('ref')}, {candidate.get('kind')})"


def _render_unsupported_part(part: Mapping[str, Any]) -> str:
    unsupported = part.get("unsupported") or {}
    code = unsupported.get("code")
    # The engine writes `detail` as a fragment meant to continue a sentence. The
    # digest gives it a sentence of its own.
    detail = detail_sentence(unsupported.get("detail") or "")
    field = _unsupported_field_name(unsupported.get("pointer") or "")
    if field is None:
        return f"Not supported: {detail}".strip()
    step = (
        f"Drop `{field}` and retry."
        if code == "facet_binding_unsupported"
        else f"Drop the field named `{field}` and retry."
    )
    return f"Not supported: the {field} field. {detail} {step}".strip()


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


# `no_data` renders in `_render_part`, since its block ends with the server's pointer.
_PART_RENDERERS: dict[str, Callable[[Mapping[str, Any]], str]] = {
    "definite": _render_definite_part,
    "candidates": _render_candidates_part,
    "unsupported": _render_unsupported_part,
}


def _spec_lines(spec: Mapping[str, Any]) -> tuple[str, str]:
    resolved = spec.get("resolved") or {}
    spec_id = spec.get("spec_id", "")
    sentence = resolved.get("rendered_sentence") or ""
    return f'"{sentence}"  [{spec_id}]', _coverage_line(spec)


def _spec_block(spec: Mapping[str, Any]) -> str:
    """A definite part's full block: sentence, spec_id, confidence and coverage, measure,
    measure choice, scope choices, dropped scope entries, the sources of a measure
    whose source varies by series, other facet values, held-back years.

    The headline's sentence names the places, sides, unit and source in the user's
    terms, so no line repeats them by dcid."""
    headline, confidence_line = _spec_lines(spec)
    lines = [headline, confidence_line]
    measure = _measure_line(spec)
    if measure:
        lines.append(measure)
    choice = _measure_choice_line(spec)
    if choice:
        lines.append(choice)
    lines.extend(_scope_choice_lines(spec))
    lines.extend(_dropped_scope_entry_lines(spec))
    resolved = spec.get("resolved") or {}
    lines.extend(_per_series_lines(resolved.get("facets") or {}))
    lines.extend(_facet_options_lines(resolved))
    lines.extend(_held_back_lines(spec))
    return "\n".join(lines)


def _held_back_lines(spec: Mapping[str, Any]) -> list[str]:
    """One data line (`common.reading.held_note.held_fact_line`) per partial or
    projected run the part's coverage states that its window reaches
    (`common.reading.held_note.reached_runs`) and that bears on the years asked
    (`common.reading.held_note.pertinent`), served or left out. How to include a
    run left out belongs to get_data's `scope.window`, so no line says it here."""
    coverage = (spec.get("resolved") or {}).get("coverage") or {}
    requested = _requested_window(spec)
    return [held_fact_line(run) for run in reached_runs(coverage) if pertinent(run, requested)]


def _requested_window(spec: Mapping[str, Any]) -> object:
    """The identity's record of the years asked (`definition.identity.requested_window`)."""
    return ((spec.get("definition") or {}).get("identity") or {}).get("requested_window")


def _spec_summary(number: int, spec: Mapping[str, Any]) -> str:
    """A candidate's numbered block: sentence, spec_id, confidence, coverage, measure. Omits grounding refs."""
    headline, confidence_line = _spec_lines(spec)
    lines = [f"{number}. {headline}", f"   {confidence_line}"]
    measure = _measure_line(spec)
    if measure:
        lines.append(f"   {measure}")
    return "\n".join(lines)


def _measure_line(spec: Mapping[str, Any]) -> str | None:
    """One line saying what `spec` measures (`data_mcp.search.answer.measure`), naming no
    member indicator and no count of them.

    For example "Measure: gross disbursements · varies by sector, instrument, and
    modality." The family's publisher codes close the line, the source's label once
    before its codes, as "Source codes: World Bank IDS DT.TDS.DEGG.CD,
    DT.TDS.DEGG.KD". No line when Search states none of these.
    """
    facts = measure(spec)
    pieces: list[str] = []
    if "measure" in facts:
        pieces.append(f"Measure: {facts['measure']}")
    if "varies_by" in facts:
        pieces.append(f"varies by {joined(facts['varies_by'])}")
    if "source_codes" in facts:
        by_source: dict[str, list[str]] = {}
        for code in facts["source_codes"]:
            by_source.setdefault(code.get("source", ""), []).append(code["code"])
        named = (f"{source} {', '.join(codes)}".strip() for source, codes in by_source.items())
        pieces.append(f"Source codes: {', '.join(named)}")
    if not pieces:
        return None
    return f"{' · '.join(pieces)}."


def _measure_choice_line(spec: Mapping[str, Any]) -> str | None:
    """One line naming the elected measure, then each sibling by its own spec_id
    (`data_mcp.search.answer.measure_choice`).

    For example "Counted as gross disbursements; other counts: net
    disbursements [spec_b]; other prices: constant prices [spec_c]." No line
    when Search names no alternative.
    """
    choice = measure_choice(spec)
    if not choice:
        return None
    pieces = [f"Counted as {choice['counted_as']}"]
    for axis, lead in CHOICE_AXIS_LEADS.items():
        named = [
            f"{alternative['label']} [{alternative['spec_id']}]"
            for alternative in choice["alternatives"]
            if alternative["axis"] == axis
        ]
        if named:
            pieces.append(f"{lead}: {', '.join(named)}")
    return f"{'; '.join(pieces)}."


def _scope_choice_lines(spec: Mapping[str, Any]) -> list[str]:
    """One line per scope choice with an option the caller could ask for instead
    (`data_mcp.search.answer.scope_choices`), then one line saying how to read one.

    For example "Also published, in place of net disbursements, current USD: gross
    disbursements, current USD." An option covering only some years names them, as
    "(2011 to 2024 only)". A choice with no other option prints nothing. A new
    search in words reaches an option, so the lines name no option id.
    """
    lines = []
    served = _served_span(spec)
    for choice in scope_choices(spec):
        others = [_offered_label(option, served) for option in choice["other_options"]]
        if others:
            lines.append(
                f"Also published, in place of {choice['active']['label']}: {'; '.join(others)}."
            )
    if lines:
        lines.append("Search again naming an option above in `variable` to read it.")
    return lines


def _served_span(spec: Mapping[str, Any]) -> tuple[Any, Any] | None:
    """The years the coverage line prints for the data, `(start, end)`, or `None`."""
    coverage = (spec.get("resolved") or {}).get("coverage") or {}
    window = coverage.get("window")
    if coverage.get("kind") != "exact" or not isinstance(window, Mapping):
        return None
    served = served_window(window, held_back_of(coverage))
    return served.get("start_year"), served.get("end_year")


def _offered_label(option: Mapping[str, Any], served: tuple[Any, Any] | None) -> str:
    """The option's label, with the years it covers when they are fewer than the
    years the digest already states for the data and the label does not state them."""
    label = str(option["label"])
    years = option.get("years") or []
    if not years or [tuple(span) for span in years] == [served]:
        return label
    spans = [span_words(start, end) for start, end in years]
    if all(states_span(label, span) for span in spans):
        return label
    return f"{label} ({', '.join(spans)} only)"


def _dropped_scope_entry_lines(spec: Mapping[str, Any]) -> list[str]:
    """One line per dropped scope entry (`data_mcp.search.answer.dropped_scope_entries`):
    the option asked for, the option the answer covers instead, and why.

    For example "Not applied: asked for bilateral plus imputed multilateral aid. The
    answer covers bilateral flows only, because imputed multilateral aid covers only
    some years (2011 to 2024)." No line when Search dropped no entry.
    """
    lines = []
    for dropped in dropped_scope_entries(spec):
        asked = f"Not applied: asked for {dropped['requested']['label']}"
        served = dropped["served"]
        if served:
            lines.append(
                f"{asked}. The answer covers {served['label']}, because {dropped['reason']}."
            )
        else:
            lines.append(f"{asked}, because {dropped['reason']}.")
    return lines


def _per_series_lines(facets: Mapping[str, Any]) -> list[str]:
    """One line per facet axis whose value varies by series, as "Source varies by series." """
    return [
        f"{_axis_nouns(axis)[0].capitalize()} varies by series."
        for axis, facet in facets.items()
        if isinstance(facet, Mapping) and facet.get("selection") == "per_series"
    ]


def _facet_options_lines(resolved: Mapping[str, Any]) -> list[str]:
    """One line per facet axis whose observed values the read could be narrowed to, in
    wire order.

    An axis observed with one value holds only the elected facet's own data (for a
    composite, its component table) and prints nothing. Where a facet is elected the
    line names the other values; where none is, the read draws on every value, and
    the line names them all. Up to `_FACET_OPTIONS_CAP` values are named with their
    label and dcid, closed once by the `scope.facets` shape get_data takes; more read
    as a count, with the search field that names one where there is one.
    """
    facets = resolved.get("facets") or {}
    lines: list[str] = []
    shape_axis: str | None = None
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
        shown = [ref for ref in values if ref.get("ref") != elected]
        if not shown:
            continue
        singular, plural, field = _axis_nouns(axis)
        other = "other " if elected else ""
        if len(shown) > _FACET_OPTIONS_CAP or truncated:
            count = f"{len(shown)} or more" if truncated else str(len(shown))
            pointer = f" Name one in search's `{field}` to get it." if field else ""
            lines.append(f"{count} {other}{plural} hold this measure.{pointer}")
            continue
        noun = plural if len(shown) > 1 else singular
        named = "; ".join(_facet_value_piece(axis, ref) for ref in shown)
        lines.append(f"{(other + noun).capitalize()}: {named}.")
        shape_axis = shape_axis or axis
    if shape_axis is not None:
        shape = f'{{"{shape_axis}": {{"ref": "<dcid>"}}}}'
        lines.append(f"get_data fetches one with scope.facets {shape}.")
    return lines


def _axis_nouns(axis: str) -> tuple[str, str, str | None]:
    return _FACET_AXIS_NOUNS.get(axis, (axis, axis, None))


def _facet_value_piece(axis: str, ref: Mapping[str, Any]) -> str:
    """A facet value as its label and dcid, or its dcid alone where it has no label; a
    unit reads in words (`common.reading.figures.unit_reading`)."""
    dcid = str(ref["ref"])
    label = str(ref.get("label") or "").rstrip(".") or None
    if axis == "unit":
        label = unit_reading(dcid, label=label).label or label
    return f"{label} ({dcid})" if label and label != dcid else dcid


def _coverage_line(spec: Mapping[str, Any]) -> str:
    """ "Confidence {band}", then the years the data covers where they differ from the
    years asked, then "no data" where Search found none.

    The years are the coverage window ending at the newest complete year where runs
    left out hold its last years (`common.apis.held_back.served_window`), in words
    (`common.reading.periods.span_words`). They print beside a `latest` or open ask,
    and beside a closed range only when they differ from it."""
    resolved = spec.get("resolved") or {}
    coverage = resolved.get("coverage") or {}
    pieces = [f"Confidence {resolved.get('confidence') or 'unknown'}"]
    window = coverage.get("window")
    if coverage.get("kind") == "exact" and isinstance(window, Mapping):
        served = served_window(window, held_back_of(coverage))
        start, end = served.get("start_year"), served.get("end_year")
        requested = _requested_window(spec)
        asked = (
            isinstance(requested, Mapping)
            and requested.get("kind") == "range"
            and (requested.get("start_year"), requested.get("end_year")) == (start, end)
        )
        if not asked and (span := span_words(start, end)):
            closed = isinstance(start, int) and isinstance(end, int)
            pieces.append(f"data for {span}" if closed else f"data {span}")
    if not coverage.get("has_data"):
        pieces.append("no data")
    return " · ".join(pieces)


def _checked_count(no_data: Mapping[str, Any]) -> int:
    """How many StatVars a no_data check confirmed and found empty (`elected_count`), naming none."""
    count = no_data.get("elected_count")
    return count if isinstance(count, int) and not isinstance(count, bool) else 0


def _nearest_real_line(spec: Mapping[str, Any]) -> str:
    resolved = spec.get("resolved") or {}
    spec_id = spec.get("spec_id", "")
    sentence = resolved.get("rendered_sentence") or ""
    axis = (spec.get("relaxation") or {}).get("axis")
    lead = f"Nearby, with {axis} relaxed" if axis else "Nearby"
    line = f'{lead}: "{sentence}"  [{spec_id}]'
    measure = _measure_line(spec)
    return f"{line}\n{measure}" if measure else line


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
# The other side of a flow, which a party named on the wrong side may sit on.
_OTHER_SIDE = {"origin": "destination", "destination": "origin"}


def _named_entities(spec: Mapping[str, Any]) -> list[tuple[str, str | None]]:
    """The entities the flagged match resolved the ask's names to, each as its label
    and its flow side (`origin`, `destination`, or `None` for a place), in the order
    Search lists them. An entity with no label is left out, since its id means nothing
    to a model."""
    resolved = spec.get("resolved")
    entities = resolved.get("entities") if isinstance(resolved, Mapping) else None
    named: list[tuple[str, str | None]] = []
    for entity in entities if isinstance(entities, Sequence) else ():
        if not isinstance(entity, Mapping) or not entity.get("label"):
            continue
        role = entity.get("role")
        named.append((truncate_value(str(entity["label"])), role if role in _OTHER_SIDE else None))
    return named


def _place_gate_sentence(
    spec: Mapping[str, Any], sources: Sequence[str], *, checked: int, outside_years: bool
) -> str:
    """What the place gate says of `spec`: the entities it has no data for, each with the
    side of the flow it was read on, and, where one sits on a side, the same name on the
    other side as the role to check: "but it has no data for France as a recipient.
    Check the role each name plays, such as France as a provider, or search without
    it." With no side to check, it says only that this series has no data for them.
    With `sources` asked for, it says they have none and to search without them. A
    match that names no labelled entity reads the generic sentence. Where the data
    falls `outside_years`, it says only that the years asked have none. More than
    one series `checked` reads as the series checked."""
    named = _named_entities(spec)
    texts = [f"{label} as a {role_nouns(side)[0]}" if side else label for label, side in named]
    sided = next(((label, side) for label, side in named if side), None)
    series, have = ("the series checked", "have") if checked > 1 else ("this one series", "has")
    if outside_years:
        if sources:
            who, verb = joined(sources), "has" if len(sources) == 1 else "have"
        else:
            who, verb = (series, have) if checked > 1 else ("it", "has")
        places = f" for {joined(texts)}" if texts else ""
        return f"but {who} {verb} no data{places} in the years asked."
    if sources:
        verb = "has" if len(sources) == 1 else "have"
        places = f" for {joined(texts)}" if texts else ""
        head = f"but {joined(sources)} {verb} no data on it{places}."
    elif not named:
        return _GATE_SENTENCES[_PLACE_GATE]
    elif sided is None:
        return (
            f"but {series} {have} no data for {joined(texts)}; that says nothing of other series."
        )
    else:
        head = f"but it has no data for {joined(texts)}."
    if sided is None:
        return f"{head} Search again without the source, or for another indicator from it."
    pronoun = "the source" if sources else "it" if len(named) == 1 else "them"
    label, side = sided
    other = role_nouns(_OTHER_SIDE[side])[0]
    return (
        f"{head} Check the role each name plays, such as {label} as a {other}, or search "
        f"without {pronoun}."
    )


def _flagged_match_line(
    spec: Mapping[str, Any], part: Mapping[str, Any], *, unread: str | None
) -> str:
    """One line naming the elected variable a no_data outcome flagged as its nearest match.

    `gate` and `reason` are read from the part's `no_data` object, never from
    `spec` itself: `flagged_match` is a plain Spec with no `gate` key of its
    own. `role_incompatible` and `qualifier_not_bound` each carry their own
    wording and no gate (the refusal fires before an availability verdict);
    every other reason that flags a match fires because a quality gate
    rejected it, so the gate's sentence (`_GATE_SENTENCES`) only renders when
    `gate` is set, and an unknown gate reads `_UNKNOWN_GATE_SENTENCE`. The place
    gate names the entities the match resolved and the role to check, and any
    gate names the sources asked for (`_place_gate_sentence`). Where something
    asked for was `unread`, a gate reads as that clause.
    """
    no_data = part.get("no_data") or {}
    reason, gate = no_data.get("reason"), no_data.get("gate")
    sources = _asked_sources(part)
    spec_id = spec.get("spec_id", "")
    prefix = f"A same-variable match exists [{spec_id}]"
    if reason == "role_incompatible":
        return f"{prefix} but its declared roles cannot support this request."
    if reason == "qualifier_not_bound":
        line = f"{prefix} but does not satisfy every requested qualifier."
        sentence = (spec.get("resolved") or {}).get("rendered_sentence")
        return f'{line} It shows: "{sentence}"' if sentence else line
    if gate and unread:
        return f"{prefix} {unread}"
    if gate == _PLACE_GATE:
        sentence = _place_gate_sentence(
            spec,
            sources,
            checked=_checked_count(no_data),
            outside_years=_outside_the_years(part),
        )
        return f"{prefix} {sentence}"
    if gate:
        line = f"{prefix} {_GATE_SENTENCES.get(str(gate), _UNKNOWN_GATE_SENTENCE)}"
        if sources:
            line += f" Only {joined(sources)} was read, so also try without the source."
        return line
    return f"{prefix}."


def _unbound_qualifier_lines(unbound_qualifiers: Sequence[Mapping[str, Any]]) -> list[str]:
    """Explain each unapplied qualifier using the disposition from the wire.

    Each entry's `text` is the verbatim span that named the term; an entry
    with no `text` is skipped. Keep query order when dispositions differ.
    """
    lines = []
    for qualifier in unbound_qualifiers:
        text = qualifier.get("text")
        if not text:
            continue
        if qualifier.get("disposition") == "no_vocabulary":
            lines.append(f"{quoted_value(str(text))} is not a distinction this data records.")
        else:
            lines.append(f"{quoted_value(str(text))} names a category the search could not apply.")
    return lines


def _skills_section(envelope: Mapping[str, Any]) -> str | None:
    """The skills the specs the digest shows name, one line each, every one of them.

    Those a spec the digest shows names (`data_mcp.search.answer.shown_skill_ids`),
    so the most specific skill of the first result leads. A `None` or empty map
    renders nothing.
    """
    skills = envelope.get("skills") or {}
    ordered = shown_skill_ids(envelope)
    if not ordered:
        return None
    lines = [
        "Skills for these results; load the relevant ones with `get_skill` (argument"
        " `skill_id`) alongside `get_data`, so you have more context before formulating your reply:"
    ]
    lines.extend(_skill_line(skill_id, skills[skill_id]) for skill_id in ordered)
    return "\n".join(lines)


def _skill_line(skill_id: str, skill: Mapping[str, Any]) -> str:
    """`- id: description`. A skill's `name` equals its id, so the id alone names it."""
    description = " ".join(str(skill.get("description") or "").split())
    if len(description) > _SKILL_DESCRIPTION_CAP:
        description = description[: _SKILL_DESCRIPTION_CAP - 1].rstrip() + "…"
    return f"- {skill_id}: {description}" if description else f"- {skill_id}"


# A list of at most this many names is printed whole; a longer one is counted.
_NAMED_MOST = 8


def _warning_lines(
    warnings: Sequence[Mapping[str, Any]],
    *,
    own: str | None = None,
    departures: Sequence[Mapping[str, Any]] = (),
) -> list[str]:
    """One line per distinct warning message, in first-seen order, prefixed by the
    spec_ids it names, whole up to `_NAMED_MOST`, else counted. A message any copy of
    which names `own`, the spec of the block it renders in, or no spec at all concerns
    the block itself, so it prints bare. Search raises `direction_discarded` once per place,
    so its warnings become one line naming the places, read from the part's
    `departures` (each one's `asked`); without a departure for each, they print as
    sent."""
    specs: dict[str, dict[str, None]] = {}
    bare: set[str] = set()
    for warning in warnings:
        message = str(warning.get("message", ""))
        named = specs.setdefault(message, {})
        if (spec_id := warning.get("spec_id")) is None or spec_id == own:
            bare.add(message)
        else:
            named.setdefault(str(spec_id), None)
    discarded = _discarded_line(warnings, departures)
    lines: list[str] = []
    for warning in warnings:
        message = str(warning.get("message", ""))
        if message not in specs:
            continue
        if discarded is not None and warning.get("code") == _DIRECTION_DISCARDED:
            lines.append(discarded)
            discarded = ""
            specs.pop(message)
            continue
        named = list(specs.pop(message))
        shown = capitalised(message)
        lines.append(shown if message in bare else _prefixed(shown, named))
    return [line for line in lines if line]


_DIRECTION_DISCARDED = "direction_discarded"


def _discarded_line(
    warnings: Sequence[Mapping[str, Any]], departures: Sequence[Mapping[str, Any]]
) -> str | None:
    """The one line standing for several `direction_discarded` warnings: the places named
    whole up to `_NAMED_MOST`, else counted. `None` for one warning, or when the
    departures do not name a place for each."""
    raised = {str(w.get("message", "")) for w in warnings if w.get("code") == _DIRECTION_DISCARDED}
    places = [
        str(d["asked"])
        for d in departures
        if d.get("code") == _DIRECTION_DISCARDED and d.get("asked")
    ]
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
