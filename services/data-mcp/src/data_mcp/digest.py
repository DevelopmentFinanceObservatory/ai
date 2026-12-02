"""Renders the Search API's resolve-door response envelope into the model-facing digest.

The envelope carries one part per variable asked, in query order. Each part
is shaped by its own status (`definite`/`candidates`/`no_data`/`unsupported`),
rendered as its own block. A part's own warnings render inside its block, a
refused part (`unsupported`, or `no_data` that never resolved the ask) limited
to warnings about the caller's own input. Beneath
every block come the skills the envelope attaches to its specs, then the
envelope's diagnostics warnings as a shared trailer. `render_digest(envelope)`
is the public entry point: the digest corpus imports it to exercise rendering with no
network and no tool. A catalogue answer carries the documentation of each dataset its
scope names and the datasets of each publisher; when it names none, or a read failed,
it ends with where to read what DFO holds, the `sources` tool by
default (`SOURCES_POINTER`); a server that lists another call for it passes its own
sentence. `render_answer(envelope)` is its data-shaped twin: the
identifiers, labels, statuses, skill ids and warnings the digest names, as the
small `structuredContent` a host may hand a model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from common.held_back import held_back_of, served_window
from common.held_note import held_fact_line, include_hint, reached_runs
from common.refusal import detail_sentence
from common.skills import ordered_skill_ids

from data_mcp.scope import REASON_COPY

# Where a catalogue answer says to read what DFO holds, on a server that lists `sources`.
SOURCES_POINTER = "The `sources` tool lists what DFO holds and documents each dataset."

# The `kind`s of a scope source whose documentation the `sources` tool reads, and
# the `kind` of a publisher, whose datasets the catalogue lists.
DOCUMENTED_SOURCE_KINDS = frozenset({"dataset", "provenance"})
PUBLISHER_SOURCE_KIND = "source"

# The most sources a catalogue answer reads and renders; the rest are counted.
MAX_NAMED_SOURCES = 8

# The marker `refused` holds for a named source that was never read: its `kind`
# is missing or not a source kind, or its ref is not well-formed.
NOT_READABLE = "not_readable"

# Up to two nearest-real suggestions are ever rendered on a no_data part,
# matching the engine's own cap on how many it returns.
_NEAREST_REAL_CAP = 2

# Up to six candidates are ever rendered on a candidates part, matching the
# door's own ceiling on how many it returns. The full list stays in the
# result's `_meta` envelope; only the model-facing surface is bounded.
_CANDIDATE_CAP = 6

# Up to three facet-axis option values are ever named on a definite part's
# facet options line, matching the bounded-list style of the caps above. A
# longer list collapses to a trailing count.
_FACET_OPTIONS_CAP = 3

# Up to three facet axes ever get their own options line on a definite part,
# in wire order. A longer list collapses to a trailing count of the rest.
_FACET_OPTIONS_AXIS_CAP = 3

# Up to five skills are ever described beneath the part blocks. A longer list
# collapses to a trailing count.
_SKILL_CAP = 5

# A skill's description is written to be matched against, so it renders on
# one line, cut at this many characters.
_SKILL_DESCRIPTION_CAP = 160

# `provenance` is the facet axis name; the digest renders it as `source`,
# matching the tool's own field name for the same concept. Reused for a
# definite part's facets line, its facet options line, and for naming the
# field behind an unsupported refusal.
_AXIS_DISPLAY_NAMES: dict[str, str] = {"provenance": "source"}

# The own warnings of a part that refused (`unsupported`, or `no_data` in the
# `unresolved` category) render only these codes. Each describes something
# about the caller's own input (a phrase the lexicon didn't recognise, a facet
# it can't bind, a default it fell back to), so it bears on why this part
# refused. Every other warning on the same part belongs to an earlier step of
# the same request's pipeline, or describes an answer the part never reached
# (a defaulted time window), and has no bearing on the refusal. Every other
# status keeps every warning it carries.
_CALLER_INPUT_WARNING_CODES: frozenset[str] = frozenset(
    {
        "role_text_not_recognised",
        "time_text_not_parsed",
        "facet_binding_unsupported",
        "default_not_declared",
    }
)

# A sibling measure's `axis` and the words that introduce it on a definite
# block's measure choice line, in the order the line names them.
_CHOICE_AXIS_LEADS: dict[str, str] = {"what": "other counts", "unit": "other prices"}

# The availability statuses of a scope option the caller can ask for.
_OFFERED_STATUSES = frozenset({"available", "partial"})

# The words for each cause Search gives a dropped scope entry
# (`PartScope.dropped_entries[].cause`): what kept the entry out of the
# compile, a reason code of the option it asked for (`REASON_COPY`), or the
# cause of a conflict between two options Search declares (`search.scope.rules`
# and `search.scope.provider` in dfo-apis). Causes with a parameter
# (`both_on_<axis>`, `blocks_every_<axis>_option:<conflict>`) and a declared
# conflict's cause with no words here are worded in `_dropped_cause_words`.
_DROPPED_CAUSE_WORDS: dict[str, str] = {
    "entry_on_axis": "another choice settles that axis",
    "not_served": "the answer serves another option",
    "option_unavailable": "that option is not available here",
    "option_partial": "that option covers only some years",
    "conflicts_with_entry": "it conflicts with another choice",
    "imputed_gross_disbursements_only": (
        "imputed multilateral aid is not published on that measure basis"
    ),
    "both_composite_sources": (
        "imputed multilateral aid cannot be added to the OECD headline series"
    ),
    **REASON_COPY,
}

_BASIS_DISPLAY: dict[str, str] = {
    "declared_default": "(default)",
    "bound": "(bound)",
    "fallback": "(fallback)",
}


def render_digest(
    envelope: Mapping[str, Any],
    *,
    sources_pointer: str = SOURCES_POINTER,
    documents: Mapping[str, str] | None = None,
    refused: Mapping[str, str] | None = None,
) -> str:
    """Render the resolve door's envelope into the model-facing digest.

    One block per entry in `envelope["parts"]`, in query order, each shaped
    by that part's own status: `definite`, `candidates`, `no_data`, and
    `unsupported` each get their own rendering. A definite block also names
    each facet axis's other observed values, capped and counted, when the
    request asked for option coverage. Every spec_id the digest offers is
    followed by what it measures (`_measure_line`), which names no member
    StatVar. A part with an unrecognised status renders too, naming itself,
    rather than discarding it behind a refusal. A single-part envelope renders that one
    block bare; an envelope of two or more parts labels each block by its
    `variable_text`. A definite block also names the measure Search elected
    and each sibling measure's own spec_id (`_measure_choice_line`).
    A mixed envelope leads with Search's "Answered 2 of 3 parts.", the text of
    its `sentence_plan` tokens of segment `coverage` (`_answered_line`); an
    envelope with none has no leading line. A part whose ask named
    sources ends its block with one line saying which it asked for and
    which it excluded (`_sources_line`). Each
    part's own warnings render inside its block, though a refused part
    (`_is_refusal`) limits its warnings to those about the caller's own
    input. The skills the envelope's specs name render next, each with its
    id and description, most specific first and capped at `_SKILL_CAP`, so a
    model can load one with `get_skill`. The envelope's diagnostics warnings
    render as a shared trailer beneath everything. A catalogue answer naming no
    source ends with `sources_pointer`, the sentence saying where to read what
    DFO holds. The digest surfaces summaries and metadata only;
    `resolved.observations` values never reach it, regardless of what an
    envelope happens to carry.

    A catalogue answer whose scope names sources says DFO holds each one a read
    confirmed (`holding_sentence`), then gives each one's entry in `documents`,
    keyed by ref (`data_mcp.sources_tool.named_source_documents`): a dataset's
    documentation summary or a publisher's datasets, neither naming a tool. It
    states the sources nothing could be read for as unknown, then ends with
    `sources_pointer`. `refused` holds the code of each source whose read a
    retry would not change, or `NOT_READABLE` for one never read, which the
    digest states apart from a source that could not be read just now
    (`refused_sentence`). A declined answer names the sources its scope names.
    """
    kind = _answer_kind(envelope)
    if kind != "resolution":
        trailer = [_warning_line(warning) for warning in _diagnostics_warnings(envelope)]
        answer = _render_answer_kind(
            envelope,
            kind,
            sources_pointer=sources_pointer,
            documents=documents or {},
            refused=refused or {},
        )
        return "\n\n".join([answer, *trailer])
    parts = envelope.get("parts") or []
    if not parts:
        return "No parts were returned; the envelope could not be summarised."
    multi = len(parts) > 1
    blocks = [_render_part(index, part, multi=multi) for index, part in enumerate(parts)]
    sections = list(blocks)
    if answered := _answered_line(envelope):
        sections.insert(0, answered)
    skills = _skills_section(envelope)
    if skills is not None:
        sections.append(skills)
    trailer = [_warning_line(warning) for warning in _diagnostics_warnings(envelope)]
    return "\n\n".join([*sections, *trailer]) if trailer else "\n\n".join(sections)


def _answered_line(envelope: Mapping[str, Any]) -> str | None:
    """The text of the envelope sentence's `coverage` tokens, the "Answered N of M parts."
    the Search API opens a mixed resolution with, or None when it sends none."""
    plan = envelope.get("sentence_plan") or []
    text = "".join(token.get("text", "") for token in plan if token.get("segment") == "coverage")
    return text.strip() or None


def render_answer(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The small model-facing answer, what `render_digest` names as data.

    `structuredContent` carries this and nothing else of the envelope, since
    a host may hand it to the model whole. Per part it holds the part's
    `label` (its `variable_text`), its `status`, the `specs` a model can pass
    to `get_data` (a definite part's spec, the candidates shown, or the
    nearest real specs a `no_data` part suggests, capped exactly as the digest
    caps them), and the part's own `warnings` when it has any. The envelope's
    `status`, the ids of the skills the digest lists (under its cap), and
    its diagnostics warnings sit beside `parts`. A spec is its
    `spec_id`, its rendered sentence as `label`, and the facts the digest's
    measure line states (`_measure`); a definite part's spec adds the
    elected measure and its siblings (`_measure_choice`), each scope
    choice Search settled (`_scope_choices`) and each scope entry it left
    out (`_dropped_scope_entries`). A `no_data` part's flagged
    match is left out, since the digest names it as a reason for the refusal
    and it is no spec to retrieve.
    """
    kind = _answer_kind(envelope)
    if kind != "resolution":
        answer: dict[str, Any] = {"kind": kind, "status": None, "parts": []}
        scope: dict[str, Any] = {}
        if (place := _scope_place(envelope)) is not None:
            scope["place"] = place
        if sources := scope_sources(envelope):
            scope["sources"] = sources
        if scope:
            answer["scope"] = scope
        if kind == "declined":
            answer["reason"] = envelope.get("reason")
        warnings = _diagnostics_warnings(envelope)
        if warnings:
            answer["warnings"] = [_answer_warning(warning) for warning in warnings]
        return answer
    answer = {
        "status": envelope.get("status"),
        "parts": [_answer_part(part) for part in envelope.get("parts") or []],
    }
    if "kind" in envelope:
        answer["kind"] = kind
    skill_ids = ordered_skill_ids(envelope)[:_SKILL_CAP]
    if skill_ids:
        answer["skills"] = skill_ids
    warnings = _diagnostics_warnings(envelope)
    if warnings:
        answer["warnings"] = [_answer_warning(warning) for warning in warnings]
    return answer


def _answer_part(part: Mapping[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "label": part.get("variable_text"),
        "status": part.get("status"),
        "specs": [
            _answer_spec(spec, definite=part.get("status") == "definite")
            for spec in _answer_specs(part)
        ],
    }
    warnings = _part_warnings(part)
    if warnings:
        entry["warnings"] = [_answer_warning(warning) for warning in warnings]
    return entry


def _answer_specs(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The specs the digest offers for `part`, in the digest's order and under its caps."""
    status = part.get("status")
    if status == "definite":
        spec = part.get("spec")
        return [spec] if spec else []
    if status == "candidates":
        return list((part.get("candidates") or {}).get("specs") or [])[:_CANDIDATE_CAP]
    if status == "no_data":
        return list((part.get("no_data") or {}).get("nearest_real") or [])[:_NEAREST_REAL_CAP]
    return []


def _answer_spec(spec: Mapping[str, Any], *, definite: bool) -> dict[str, Any]:
    entry = {
        "spec_id": spec.get("spec_id"),
        "label": (spec.get("resolved") or {}).get("rendered_sentence"),
        **_measure(spec),
    }
    if not definite:
        return entry
    entry.update(_measure_choice(spec))
    if scope_choices := _scope_choices(spec):
        entry["scope_choices"] = scope_choices
    if dropped := _dropped_scope_entries(spec):
        entry["dropped_scope_entries"] = dropped
    return entry


def _answer_warning(warning: Mapping[str, Any]) -> dict[str, Any]:
    entry = {"code": warning.get("code"), "message": warning.get("message", "")}
    if warning.get("spec_id") is not None:
        entry["spec_id"] = warning["spec_id"]
    return entry


def _render_part(index: int, part: Mapping[str, Any], *, multi: bool) -> str:
    status = part.get("status")
    renderer = _PART_RENDERERS.get(status)
    body = renderer(part) if renderer is not None else _render_unknown_part(status)
    if sources := _sources_line(part):
        body = f"{body}\n{sources}"
    if multi:
        body = f"{_part_label(index, part)}\n{body}"
    warnings = [_warning_line(warning) for warning in _part_warnings(part)]
    return "\n\n".join([body, *warnings]) if warnings else body


def _sources_line(part: Mapping[str, Any]) -> str | None:
    """One line saying which sources the part's ask named or excluded, as Search read them.

    Read from the part's `restatement.sources`, so only sources the caller
    asked about appear. Each reads as the caller's wording, whether it was
    asked for or excluded, and what Search resolved it to: the ref, with the
    label when the part's spec names one. A wording Search could not resolve
    carries no ref, and renders as the wording alone. For example `Sources:
    asked for "IDS", read as World Bank International Debt Statistics (IDS)
    (provenance/WorldBankInternationalDebtStatistics) · excluded "CRS", read
    as provenance/OECDCreditorReportingSystem.` No line when the part named
    no source.
    """
    sources = (part.get("restatement") or {}).get("sources") or []
    if not sources:
        return None
    labels = _spec_ref_labels(part.get("spec") or {})
    pieces = [_source_piece(source, labels) for source in sources]
    return f"Sources: {' · '.join(pieces)}."


def _source_piece(source: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    verb = "excluded" if source.get("polarity") == "exclude" else "asked for"
    piece = f'{verb} "{source.get("text")}"'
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
    return f'Part {index + 1}: "{text}"' if text else f"Part {index + 1}:"


def _render_unknown_part(status: Any) -> str:
    return f"Unrecognised part status {status!r}; this part could not be summarised."


def _render_definite_part(part: Mapping[str, Any]) -> str:
    return _spec_block(part.get("spec") or {})


def _render_candidates_part(part: Mapping[str, Any]) -> str:
    candidates = part.get("candidates") or {}
    specs = candidates.get("specs") or []
    shown = specs[:_CANDIDATE_CAP]
    header = (
        f"{len(shown)} candidate interpretations — the chosen spec_id is the "
        "handle for retrieving the data."
    )
    blocks = [_spec_summary(index + 1, spec) for index, spec in enumerate(shown)]
    sections = [header, *blocks]
    if candidates.get("truncated") or len(specs) > len(shown):
        sections.append("More candidates exist than are shown here.")
    return "\n\n".join(sections)


def _render_no_data_part(part: Mapping[str, Any]) -> str:
    no_data = part.get("no_data") or {}
    reason = no_data.get("reason")
    unbound_qualifiers = no_data.get("unbound_qualifiers") or []
    if no_data.get("category") == "unresolved":
        header = f"The ask could not be resolved (reason: {reason})."
    elif reason == "qualifier_not_bound" and no_data.get("flagged_match"):
        header = _unapplied_phrase_header(unbound_qualifiers)
    else:
        header = f"Resolved, but no data is available (reason: {reason})."
    sections = [header]
    if message := no_data.get("message"):
        sections.append(message)
    sections.extend(_ambiguous_entity_lines(no_data, part.get("sentence_plan") or []))
    sections.extend(_ambiguous_source_lines(no_data.get("ambiguous_sources") or []))
    checked = _checked_count(no_data)
    if checked:
        sections.append(f"Checked {checked:,} StatVar{'' if checked == 1 else 's'}.")
    nearest_real = (no_data.get("nearest_real") or [])[:_NEAREST_REAL_CAP]
    sections.extend(_nearest_real_line(spec) for spec in nearest_real)
    flagged_match = no_data.get("flagged_match")
    if flagged_match:
        gate = no_data.get("gate")
        sections.append(_flagged_match_line(flagged_match, reason=reason, gate=gate))
        if reason == "qualifier_not_bound":
            sections.extend(_unbound_qualifier_lines(unbound_qualifiers))
    return "\n\n".join(sections)


def _unapplied_phrase_header(unbound_qualifiers: Sequence[Mapping[str, Any]]) -> str:
    """The heading of a `qualifier_not_bound` part that flagged a same-variable match.

    The data exists without the phrase, so the heading states a refusal to
    apply it: the quoted phrases in query order without repeats, or "every
    phrase" when no entry carries text.
    """
    texts = list(dict.fromkeys(str(q["text"]) for q in unbound_qualifiers if q.get("text")))
    quoted = [f'"{text}"' for text in texts]
    if not quoted:
        named = "every phrase of this ask"
    elif len(quoted) == 1:
        named = quoted[0]
    elif len(quoted) == 2:
        named = f"{quoted[0]} and {quoted[1]}"
    else:
        named = f"{', '.join(quoted[:-1])}, and {quoted[-1]}"
    return (
        f"Search found matching data but could not apply {named} to it, so this part has "
        "no answer (reason: qualifier_not_bound)."
    )


def _ambiguous_entity_lines(
    no_data: Mapping[str, Any], sentence_plan: Sequence[Mapping[str, Any]]
) -> list[str]:
    """One line per `ambiguous_entities` group, naming each candidate's dcid, then how to settle it.

    Groups are numbered by their index, since two groups can share a wording
    ("aid from Congo to Congo" asks "Congo" for each end). A group's role is
    the `role_text` of the row its options pin to a candidate, else the role
    of the sentence slot sharing its `entity_choice`. An option settles the
    group its `entity_choice` names or, without one, every group its
    mentions name. Candidates are capped at `_CANDIDATE_CAP`, with a trailing
    count of the rest.
    """
    groups = no_data.get("ambiguous_entities") or []
    if not groups:
        return []
    options = no_data.get("options") or []
    lines = []
    for index, group in enumerate(groups):
        text = group.get("text")
        candidates = group.get("candidates") or []
        settling = [
            option
            for option in options
            if option.get("entity_choice") == index
            or (option.get("entity_choice") is None and text in (option.get("mentions") or []))
        ]
        role = _ambiguous_entity_role(
            settling, refs={candidate.get("ref") for candidate in candidates}
        ) or next(
            (
                token.get("role")
                for token in sentence_plan
                if token.get("entity_choice") == index and token.get("role")
            ),
            None,
        )
        shown = [_candidate_piece(candidate) for candidate in candidates[:_CANDIDATE_CAP]]
        remaining = len(candidates) - len(shown)
        tail = f", and {remaining} more" if remaining > 0 else ""
        named = f'Entity {index + 1}, "{text}"' + (f" ({role})" if role else "")
        lines.append(f"{named}, could mean: {'; '.join(shown)}{tail}.")
    lines.append(
        "Ask the user which one each entity means, then resend its row with the chosen "
        "candidate's dcid as `dcid`, keeping its `text` and `role`."
    )
    return lines


def _ambiguous_entity_role(options: Sequence[Mapping[str, Any]], *, refs: set[Any]) -> str | None:
    """The one `role_text` on the rows `options` pin to a dcid in `refs`, or None when they state none or several."""
    roles = {
        entity.get("role_text")
        for option in options
        for data_part in (option.get("data_query") or {}).get("parts") or []
        for entity in data_part.get("entities") or []
        if entity.get("dcid") in refs and entity.get("role_text")
    }
    return roles.pop() if len(roles) == 1 else None


def _ambiguous_source_lines(groups: Sequence[Mapping[str, Any]]) -> list[str]:
    """One line per ambiguous source wording, naming each source it could mean.

    Each candidate reads as its label, then its ref and kind (`provenance`,
    `dataset` or `source`), so a model can ask the user which one is meant.
    Candidates are capped at `_CANDIDATE_CAP`, with a trailing count of the rest.
    """
    lines = []
    for group in groups:
        candidates = group.get("candidates") or []
        shown = [_candidate_piece(candidate) for candidate in candidates[:_CANDIDATE_CAP]]
        remaining = len(candidates) - len(shown)
        tail = f", and {remaining} more" if remaining > 0 else ""
        lines.append(f'"{group.get("text")}" could mean: {"; ".join(shown)}{tail}.')
    return lines


def _candidate_piece(candidate: Mapping[str, Any]) -> str:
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


_PART_RENDERERS: dict[str, Callable[[Mapping[str, Any]], str]] = {
    "definite": _render_definite_part,
    "candidates": _render_candidates_part,
    "no_data": _render_no_data_part,
    "unsupported": _render_unsupported_part,
}


def _spec_lines(spec: Mapping[str, Any]) -> tuple[str, str]:
    resolved = spec.get("resolved") or {}
    spec_id = spec.get("spec_id", "")
    sentence = resolved.get("rendered_sentence") or ""
    confidence = resolved.get("confidence") or "unknown"
    coverage = _coverage_line(resolved.get("coverage") or {})
    return f'"{sentence}"  [{spec_id}]', f"confidence {confidence} · {coverage}"


def _spec_block(spec: Mapping[str, Any]) -> str:
    """A definite part's full block: sentence, spec_id, confidence, coverage, measure, measure choice, scope choices, dropped scope entries, entities, facets, facet options, held-back years."""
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
    entities = resolved.get("entities") or []
    if entities:
        lines.append(_entities_line(entities))
    facets = resolved.get("facets") or {}
    if facets:
        lines.append(_facets_line(facets))
    lines.extend(_facet_options_lines(resolved.get("facet_options") or []))
    lines.extend(_held_back_lines(resolved.get("coverage") or {}))
    return "\n".join(lines)


def _held_back_lines(coverage: Mapping[str, Any]) -> list[str]:
    """One data line per partial or projected run the part's coverage states
    that its window reaches (`common.held_note.reached_runs`), served or
    left out (`common.held_note.held_fact_line`), then the line naming the
    window member get_data serves the runs left out under (`include_hint`)."""
    runs = reached_runs(coverage)
    hint = include_hint(runs)
    return [*(held_fact_line(run) for run in runs), *([hint] if hint else [])]


def _spec_summary(number: int, spec: Mapping[str, Any]) -> str:
    """A candidate's numbered block: sentence, spec_id, confidence, coverage, measure. Omits grounding refs."""
    headline, confidence_line = _spec_lines(spec)
    lines = [f"{number}. {headline}", f"   {confidence_line}"]
    measure = _measure_line(spec)
    if measure:
        lines.append(f"   {measure}")
    return "\n".join(lines)


def _measure(spec: Mapping[str, Any]) -> dict[str, Any]:
    """What `spec` measures, as data: Search's `measure` label, the family's `member_count`, whether that count is exact, and the axes its members vary along.

    The count is `resolved.stat_vars.member_count`, exact unless
    `member_count_exact` is false. A count of zero is left out. An axis is a
    slot with a constraint property that `inapplicable_slots` does not list,
    unbound or bound to a set or an expanded value, named by its label. No
    member StatVar is named. A fact Search does not state is left out.
    """
    resolved = spec.get("resolved") or {}
    stat_vars = resolved.get("stat_vars") or {}
    facts: dict[str, Any] = {}
    label = (resolved.get("shape") or {}).get("label")
    if isinstance(label, str) and label:
        facts["measure"] = label
    count = stat_vars.get("member_count")
    if isinstance(count, int) and not isinstance(count, bool) and count > 0:
        facts["member_count"] = count
        facts["member_count_exact"] = stat_vars.get("member_count_exact") is not False
    axes = _varying_axes(resolved)
    if axes:
        facts["varies_by"] = axes
    if codes := source_codes(spec):
        facts["source_codes"] = codes
    return facts


def source_codes(spec: Mapping[str, Any]) -> list[dict[str, str]]:
    """The publisher codes of the family `spec` answers, as `{"code", "source"}` entries in wire order.

    The codes are `resolved.stat_vars.source_codes`, each a code and the
    provenance dcid that issues it. `source` is the label of the provenance
    the spec binds (`resolved.facets.provenance`) when that is the code's
    provenance, and is left out otherwise, so the code stands alone. Empty
    when Search states no codes.
    """
    resolved = spec.get("resolved") or {}
    bound = (resolved.get("facets") or {}).get("provenance") or {}
    ref, label = bound.get("ref"), bound.get("label")
    codes: list[dict[str, str]] = []
    for entry in (resolved.get("stat_vars") or {}).get("source_codes") or []:
        code = entry.get("code") if isinstance(entry, Mapping) else None
        if not isinstance(code, str) or not code:
            continue
        named = isinstance(ref, str) and entry.get("provenance") == ref and label
        codes.append({"code": code, "source": label} if named else {"code": code})
    return codes


def _varying_axes(resolved: Mapping[str, Any]) -> list[str]:
    """The label of each slot `resolved` leaves open along a constraint property, in slot order."""
    inapplicable = set(resolved.get("inapplicable_slots") or [])
    axes: list[str] = []
    for slot in resolved.get("slots") or []:
        if not isinstance(slot, Mapping):
            continue
        key = slot.get("key") or {}
        prop = (key.get("property") or {}).get("ref")
        if not isinstance(prop, str) or prop in inapplicable:
            continue
        binding = slot.get("binding") or {}
        if binding.get("kind") == "value" and not (slot.get("expansion") or {}).get("added"):
            continue
        axes.append(key.get("label") or (key.get("property") or {}).get("label") or prop)
    return axes


def _measure_line(spec: Mapping[str, Any]) -> str | None:
    """One line saying what `spec` measures (`_measure`), naming no member StatVar.

    For example "Measure: gross disbursements · 3,687 StatVars varying by
    sector, instrument." A count Search states as a floor reads "at least".
    The family's publisher codes close the line, the source's label once
    before its codes, as "Source codes: World Bank IDS DT.TDS.DEGG.CD,
    DT.TDS.DEGG.KD". No line when Search states none of these.
    """
    facts = _measure(spec)
    pieces: list[str] = []
    if "measure" in facts:
        pieces.append(f"Measure: {facts['measure']}")
    if "member_count" in facts:
        count = facts["member_count"]
        floor = "" if facts["member_count_exact"] else "at least "
        noun = "StatVar" if count == 1 and not floor else "StatVars"
        counted = f"{floor}{count:,} {noun}"
        if "varies_by" in facts:
            counted += f" varying by {', '.join(facts['varies_by'])}"
        pieces.append(counted)
    if "source_codes" in facts:
        by_source: dict[str, list[str]] = {}
        for code in facts["source_codes"]:
            by_source.setdefault(code.get("source", ""), []).append(code["code"])
        named = (f"{source} {', '.join(codes)}".strip() for source, codes in by_source.items())
        pieces.append(f"Source codes: {', '.join(named)}")
    if not pieces:
        return None
    return f"{' · '.join(pieces)}."


def _measure_choice(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The measure Search elected for `spec` and the sibling measures it could answer with, as data.

    `counted_as` is `resolved.measure_label`. `alternatives` holds each
    `resolved.alternative_measures` entry as `{spec_id, label, axis}`, in wire
    order: axis "what" counts the flow another way ("net disbursements"),
    axis "unit" switches its prices ("constant prices"). An entry missing its
    spec_id or label, or on another axis, is left out. Empty when no
    alternative remains, since the measure line already says what `spec`
    measures.
    """
    resolved = spec.get("resolved") or {}
    label = resolved.get("measure_label")
    alternatives: list[dict[str, Any]] = []
    for alternative in resolved.get("alternative_measures") or []:
        spec_id = (alternative.get("definition") or {}).get("spec_id")
        alternative_label = alternative.get("label")
        axis = alternative.get("axis")
        if spec_id and alternative_label and axis in _CHOICE_AXIS_LEADS:
            alternatives.append({"spec_id": spec_id, "label": alternative_label, "axis": axis})
    if not isinstance(label, str) or not label or not alternatives:
        return {}
    return {"counted_as": label, "alternatives": alternatives}


def _measure_choice_line(spec: Mapping[str, Any]) -> str | None:
    """One line naming the elected measure, then each sibling by its own spec_id (`_measure_choice`).

    For example "Counted as gross disbursements; other counts: net
    disbursements [spec_b]; other prices: constant prices [spec_c]." No line
    when Search names no alternative.
    """
    choice = _measure_choice(spec)
    if not choice:
        return None
    pieces = [f"Counted as {choice['counted_as']}"]
    for axis, lead in _CHOICE_AXIS_LEADS.items():
        named = [
            f"{alternative['label']} [{alternative['spec_id']}]"
            for alternative in choice["alternatives"]
            if alternative["axis"] == axis
        ]
        if named:
            pieces.append(f"{lead}: {', '.join(named)}")
    return f"{'; '.join(pieces)}."


def _scope_choices(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each scope choice Search settled for `spec`, as data, in wire order.

    Reads `resolved.scope_choices.choices`. An entry is `{axis, provenance,
    active, other_options}`: `active` is the option in force as
    `{option_id, label}`, and `other_options` holds the option ids the
    caller could ask for instead, the options whose availability is
    `available` or `partial`. An unavailable option is left out. A choice
    missing its axis or its active option is left out. Empty when Search
    states no scope choice.
    """
    part_scope = (spec.get("resolved") or {}).get("scope_choices") or {}
    choices: list[dict[str, Any]] = []
    for choice in part_scope.get("choices") or []:
        axis = choice.get("axis")
        active_id = choice.get("active")
        if not axis or not active_id:
            continue
        options = choice.get("options") or []
        active = next((o for o in options if o.get("option_id") == active_id), {})
        others = [
            option["option_id"]
            for option in options
            if option.get("option_id") not in (None, active_id)
            and (option.get("availability") or {}).get("status") in _OFFERED_STATUSES
        ]
        choices.append(
            {
                "axis": axis,
                "provenance": choice.get("provenance"),
                "active": {"option_id": active_id, "label": active.get("label") or active_id},
                "other_options": others,
            }
        )
    return choices


def _scope_choice_lines(spec: Mapping[str, Any]) -> list[str]:
    """One line per scope choice (`_scope_choices`): axis, active option, provenance, other options.

    For example "Scope choice sector: Health incl. population and
    reproductive health (default); 1 other option available [sector:120]."
    The other options are counted and named by option id; no line names a
    sample of codes or members. No line when Search states no scope choice.
    """
    lines = []
    for choice in _scope_choices(spec):
        others = choice["other_options"]
        if others:
            noun = "option" if len(others) == 1 else "options"
            tail = f"{len(others)} other {noun} available [{', '.join(others)}]"
        else:
            tail = "no other option available"
        active = choice["active"]["label"]
        provenance = f" ({choice['provenance']})" if choice["provenance"] else ""
        lines.append(f"Scope choice {choice['axis']}: {active}{provenance}; {tail}.")
    return lines


def _dropped_scope_entries(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each entry Search left out of `spec`'s scope, as data, in wire order.

    Reads `resolved.scope_choices.dropped_entries`: an option the request's
    words asked for (`explicit`) or an earlier turn carried (`carried`) that
    the part does not serve. An entry is `{axis, requested, provenance,
    served, cause, reason}`: `requested` and `served` are `{option_id,
    label}`, `served` the option the axis's choice holds instead, or `None`
    when the part has no choice on that axis; `cause` is Search's code and
    `reason` it in words (`_dropped_cause_words`). An option the part's
    choice does not list is labelled by its id. An entry missing its axis or
    option is left out. Empty when Search dropped no entry.
    """
    part_scope = (spec.get("resolved") or {}).get("scope_choices") or {}
    choices = {choice.get("axis"): choice for choice in part_scope.get("choices") or []}
    dropped: list[dict[str, Any]] = []
    for item in part_scope.get("dropped_entries") or []:
        entry = item.get("entry") or {}
        axis, option_id = entry.get("axis"), entry.get("option_id")
        if not axis or not option_id:
            continue
        choice = choices.get(axis) or {}
        options = {option.get("option_id"): option for option in choice.get("options") or []}
        requested = options.get(option_id) or {}
        active_id = choice.get("active")
        served = (
            {
                "option_id": active_id,
                "label": (options.get(active_id) or {}).get("label") or active_id,
            }
            if active_id
            else None
        )
        cause = item.get("cause") or ""
        dropped.append(
            {
                "axis": axis,
                "requested": {"option_id": option_id, "label": requested.get("label") or option_id},
                "provenance": entry.get("provenance"),
                "served": served,
                "cause": cause,
                "reason": _dropped_cause_words(
                    cause, axis=axis, availability=requested.get("availability") or {}
                ),
            }
        )
    return dropped


def _dropped_cause_words(cause: str, *, axis: str, availability: Mapping[str, Any]) -> str:
    """`cause`, a dropped scope entry's cause code, in words.

    A partial requested option adds the years it covers, as "(2011 to
    2024)". A declared conflict's cause with no words of its own, one the
    requested option's `conflicts_with` availability names, reads as a
    conflict. Any other cause with no words of its own, such as one this
    release does not know, says only that Search could not apply the entry.
    Both keep the code in brackets.
    """
    if cause == "axis_absent":
        words = f"this answer has no {axis} choice"
    elif cause == "option_unknown":
        words = f"this answer offers no such {axis} option"
    elif cause.startswith("both_on_"):
        words = f"two entries ask for the {cause.removeprefix('both_on_')} choice"
    elif cause.startswith("blocks_every_"):
        blocked = cause.removeprefix("blocks_every_").split("_option", 1)[0]
        words = f"it rules out every {blocked} option"
    elif cause in _DROPPED_CAUSE_WORDS:
        words = _DROPPED_CAUSE_WORDS[cause]
    elif (
        availability.get("code") == "conflicts_with"
        and isinstance(detail := availability.get("detail"), Mapping)
        and detail.get("cause") == cause
    ):
        words = f"{REASON_COPY['conflicts_with']} [{cause}]"
    else:
        words = f"Search could not apply it [{cause}]"
    spans = availability.get("years") or []
    if availability.get("status") == "partial" and spans:
        covered = ", ".join(f"{start} to {end}" for start, end in spans)
        words = f"{words} ({covered})"
    return words


def _dropped_scope_entry_lines(spec: Mapping[str, Any]) -> list[str]:
    """One line per dropped scope entry (`_dropped_scope_entries`): the option asked for, its provenance, the option served, and why.

    For example "Scope choice provider not applied: asked for bilateral
    plus imputed multilateral (explicit); served bilateral, because imputed
    multilateral aid covers only some years (2011 to 2024)." No line when
    Search dropped no entry.
    """
    lines = []
    for dropped in _dropped_scope_entries(spec):
        provenance = f" ({dropped['provenance']})" if dropped["provenance"] else ""
        asked = f"asked for {dropped['requested']['label']}{provenance}"
        served = dropped["served"]
        lead = f"{asked}; served {served['label']}" if served else asked
        lines.append(
            f"Scope choice {dropped['axis']} not applied: {lead}, because {dropped['reason']}."
        )
    return lines


def _entities_line(entities: Sequence[Mapping[str, Any]]) -> str:
    pieces = [
        f"{entity.get('role')} {entity.get('label') or entity.get('ref')} ({entity.get('ref')})"
        for entity in entities
    ]
    return " · ".join(pieces)


def _facets_line(facets: Mapping[str, Any]) -> str:
    return " · ".join(_facet_piece(axis, facet) for axis, facet in facets.items())


def _facet_piece(axis: str, facet: Mapping[str, Any]) -> str:
    display_axis = _AXIS_DISPLAY_NAMES.get(axis, axis)
    if facet.get("selection") == "per_series":
        return f"{display_axis} varies per series"
    label = facet.get("label") or facet.get("ref") or ""
    piece = f"{display_axis} {label}".strip()
    basis = _BASIS_DISPLAY.get(facet.get("basis", ""), "")
    return f"{piece} {basis}".strip() if basis else piece


def _facet_options_lines(facet_options: Sequence[Mapping[str, Any]]) -> list[str]:
    """Up to `_FACET_OPTIONS_AXIS_CAP` axis lines from a definite spec's `facet_options`, in wire order.

    Populated only when the search request turned on option coverage. An axis
    with no observed value is already omitted upstream, so every entry here
    names at least one value. More axes than the cap collapse to one trailing
    line naming how many were left out.
    """
    lines = [_facet_axis_line(axis_options) for axis_options in facet_options]
    lines = [line for line in lines if line is not None]
    shown = lines[:_FACET_OPTIONS_AXIS_CAP]
    remaining = len(lines) - len(shown)
    if remaining > 0:
        shown.append(f"and {remaining} more axes with options.")
    return shown


def _facet_axis_line(axis_options: Mapping[str, Any]) -> str | None:
    """One line naming an axis's other observed values, by the ref `get_data`'s own `facets` scope takes.

    Named by the axis's raw wire name (`provenance`, not `source`), since
    that is the key `get_data`'s `facets` scope is keyed by. A display name
    here would name a field the caller cannot pass. Each value renders as its
    dcid, the handle `get_data` accepts, with its label alongside for
    readability.
    """
    axis = axis_options.get("axis")
    values_all = [_facet_option_label(option) for option in axis_options.get("options") or []]
    values_all = [value for value in values_all if value]
    if not values_all:
        return None
    shown = values_all[:_FACET_OPTIONS_CAP]
    remaining = len(values_all) - len(shown)
    if remaining > 0:
        tail = f", and {remaining} more"
    elif axis_options.get("truncated"):
        # The wire truncated its own list before this cap ever applied, so
        # there is more beyond what's shown even though the local remainder
        # is zero.
        tail = ", and more"
    else:
        tail = ""
    return f"{axis} options for get_data: {', '.join(shown)}{tail}."


def _facet_option_label(option: Mapping[str, Any]) -> str | None:
    ref = (option.get("value") or {}).get("ref") or {}
    dcid = ref.get("ref")
    label = ref.get("label")
    if dcid and label:
        return f"{dcid} ({label})"
    return dcid or label


def _coverage_line(coverage: Mapping[str, Any]) -> str:
    kind = coverage.get("kind")
    data_word = "has data" if coverage.get("has_data") else "no data"
    if kind == "exact":
        return _coverage_exact_line(coverage, data_word)
    if kind == "breadth":
        return _coverage_breadth_line(coverage, data_word)
    return data_word


def _coverage_exact_line(coverage: Mapping[str, Any], data_word: str) -> str:
    """The observation count and window of an exact coverage, the window ending
    at the newest complete year where runs left out hold its last years
    (`common.held_back.served_window`)."""
    count = coverage.get("observation_count")
    window = coverage.get("window")
    if isinstance(window, Mapping):
        window = served_window(window, held_back_of(coverage))
    window = _window_text(window)
    lead = f"{count} observations" if count is not None else "observations"
    prefix = f"{lead}, {window}" if window else lead
    return f"{prefix} · {data_word}"


def _coverage_breadth_line(coverage: Mapping[str, Any], data_word: str) -> str:
    dims = coverage.get("dimensions") or []
    dims_text = ", ".join(f"{dim.get('count')} {dim.get('label')}" for dim in dims)
    return f"{dims_text} · {data_word}" if dims_text else data_word


def _window_text(window: Mapping[str, Any] | None) -> str:
    if not window:
        return ""
    start, end = window.get("start_year"), window.get("end_year")
    if start is not None and end is not None:
        return f"{start}-{end}"
    if start is not None:
        return f"since {start}"
    if end is not None:
        return f"through {end}"
    return ""


def _checked_count(no_data: Mapping[str, Any]) -> int:
    """How many StatVars a no_data check confirmed and found empty (`elected_count`), naming none."""
    count = no_data.get("elected_count")
    return count if isinstance(count, int) and not isinstance(count, bool) else 0


def _nearest_real_line(spec: Mapping[str, Any]) -> str:
    resolved = spec.get("resolved") or {}
    spec_id = spec.get("spec_id", "")
    sentence = resolved.get("rendered_sentence") or ""
    line = f'Nearby: "{sentence}"  [{spec_id}]'
    relaxation = spec.get("relaxation") or {}
    axis = relaxation.get("axis")
    line = f"{line} — relaxed {axis}" if axis else line
    measure = _measure_line(spec)
    return f"{line}\n{measure}" if measure else line


def _flagged_match_line(spec: Mapping[str, Any], *, reason: Any, gate: Any) -> str:
    """One line naming the elected variable a no_data outcome flagged as its nearest match.

    `gate` and `reason` are read from the outer `no_data` object, never from
    `spec` itself: `flagged_match` is a plain Spec with no `gate` key of its
    own. `role_incompatible` and `qualifier_not_bound` each carry their own
    wording and no gate (the refusal fires before an availability verdict);
    every other reason that flags a match fires because a quality gate
    rejected it, so the gate sentence only renders when `gate` is set.
    """
    spec_id = spec.get("spec_id", "")
    prefix = f"A same-variable match exists [{spec_id}]"
    if reason == "role_incompatible":
        return f"{prefix} but its declared roles cannot support this request."
    if reason == "qualifier_not_bound":
        line = f"{prefix} but does not satisfy every requested qualifier."
        sentence = (spec.get("resolved") or {}).get("rendered_sentence")
        return f'{line} It shows: "{sentence}"' if sentence else line
    if gate:
        return f"{prefix} but failed quality gate {gate}."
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
            lines.append(f'"{text}" is not a distinction this data records.')
        else:
            lines.append(f'"{text}" names a category the search could not apply.')
    return lines


def _skills_section(envelope: Mapping[str, Any]) -> str | None:
    """The skills the envelope attaches to its specs: one line each, up to `_SKILL_CAP`.

    Ordered by `common.skills.ordered_skill_ids`, so the most specific skill
    of the first result leads. A `None` or empty map renders nothing.
    """
    skills = envelope.get("skills") or {}
    if not skills:
        return None
    ordered = ordered_skill_ids(envelope)
    shown = ordered[:_SKILL_CAP]
    lines = ["Skills for these results; get_skill loads one by id:"]
    lines.extend(_skill_line(skill_id, skills[skill_id]) for skill_id in shown)
    remaining = len(ordered) - len(shown)
    if remaining > 0:
        lines.append(f"and {remaining} more skill{'s' if remaining > 1 else ''}.")
    return "\n".join(lines)


def _skill_line(skill_id: str, skill: Mapping[str, Any]) -> str:
    """`- id: description`. A skill's `name` equals its id, so the id alone names it."""
    description = " ".join(str(skill.get("description") or "").split())
    if len(description) > _SKILL_DESCRIPTION_CAP:
        description = description[: _SKILL_DESCRIPTION_CAP - 1].rstrip() + "…"
    return f"- {skill_id}: {description}" if description else f"- {skill_id}"


def _answer_kind(envelope: Mapping[str, Any]) -> str:
    """The resolve answer's `kind`. A body with no `kind` predates the
    discriminator and is a resolution: the parts, as every body was."""
    return str(envelope.get("kind") or "resolution")


def _scope_place(envelope: Mapping[str, Any]) -> dict[str, Any] | None:
    """A catalogue or declined answer's confirmed country, `{ref, label}`, or `None`."""
    place = (envelope.get("scope") or {}).get("place")
    if not isinstance(place, Mapping) or not place.get("ref"):
        return None
    return {"ref": place["ref"], "label": place.get("label") or place["ref"]}


def scope_sources(envelope: Mapping[str, Any]) -> list[dict[str, str]]:
    """The sources a catalogue or declined answer's scope names, `{ref, label, kind}`
    each, in query order, a repeated ref once; empty when it names none, as a body
    from before the field does. `kind` is the graph's: `dataset` or `provenance`,
    whose documentation the `sources` tool reads, or `source`, a publisher. An item
    with no `kind` breaks the resolve contract and comes back without one."""
    named: dict[str, dict[str, str]] = {}
    for source in (envelope.get("scope") or {}).get("sources") or ():
        if not isinstance(source, Mapping) or not source.get("ref"):
            continue
        ref = str(source["ref"])
        if ref in named:
            continue
        entry = {"ref": ref, "label": str(source.get("label") or ref)}
        if kind := source.get("kind"):
            entry["kind"] = str(kind)
        named[ref] = entry
    return list(named.values())


def named_sources(
    envelope: Mapping[str, Any],
    documents: Mapping[str, str],
    refused: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """The first `MAX_NAMED_SOURCES` of a catalogue answer's `scope_sources`, each
    with what `documents` holds for it, and how many more the scope names.

    A `dataset` or `provenance` with an entry carries it as `documentation`, a
    publisher (`source`) as `datasets`, the catalogue's lines for it
    (`data_mcp.sources_tool.named_source_documents`). Any other source carries
    `unread: True`: its read failed or ran out of search's time. One whose ref
    has a code in `refused` carries it as `refused`: a refusal a retry would not
    change, or `NOT_READABLE` for a source never read. A publisher whose document
    is `""` is one the catalogue groups no datasets under, and carries
    `unlisted: True`.
    """
    sources = scope_sources(envelope)
    shown: list[dict[str, Any]] = []
    for source in sources[:MAX_NAMED_SOURCES]:
        text = documents.get(source["ref"])
        kind = source.get("kind")
        if text == "" and kind == PUBLISHER_SOURCE_KIND:
            shown.append({**source, "unlisted": True})
        elif text and kind in DOCUMENTED_SOURCE_KINDS:
            shown.append({**source, "documentation": text})
        elif text and kind == PUBLISHER_SOURCE_KIND:
            shown.append({**source, "datasets": text})
        elif code := (refused or {}).get(source["ref"]):
            shown.append({**source, "refused": code})
        else:
            shown.append({**source, "unread": True})
    return shown, len(sources) - len(shown)


def holding_sentence(shown: Sequence[Mapping[str, Any]]) -> str:
    """What the reads confirmed DFO holds of the sources a catalogue answer names:
    each dataset whose documentation was read, and data from each publisher the
    catalogue lists datasets under. A source unread, refused or unlisted is left
    out, as are sources past the shown ones, so this is `""` when no read
    confirmed a holding."""
    held = [
        f"data from {source['label']}" if "datasets" in source else source["label"]
        for source in shown
        if "documentation" in source or "datasets" in source
    ]
    return f"DFO holds {', '.join(held)}." if held else ""


def holding_question(shown: Sequence[Mapping[str, Any]], more: int, *, subject: str = "it") -> str:
    """`what it holds from them`, or `from it` for one named source."""
    pronoun = "it" if len(shown) + more == 1 else "them"
    return f"what {subject} holds from {pronoun}"


def unread_sentence(shown: Sequence[Mapping[str, Any]]) -> str | None:
    """The named sources whose read failed in a way a retry may change, stated as
    unknown, or `None` when there are none."""
    unread = [_unread_phrase(source) for source in shown if source.get("unread")]
    if not unread:
        return None
    return f"Could not be read just now, {_unknown(len(unread))}: {'; '.join(unread)}."


def _unknown(count: int) -> str:
    return f"so whether DFO holds {'it' if count == 1 else 'them'} is unknown"


def refused_sentence(shown: Sequence[Mapping[str, Any]]) -> str | None:
    """The named sources whose read a retry would not change, or `None` when there
    are none. Each code states what happened to the read and nothing more: no
    refusal says the graph holds no such source, so every source reads as
    unknown, and only the `sources` catalogue proves a dataset's absence."""
    by_code: dict[str, list[Mapping[str, Any]]] = {}
    for source in shown:
        if code := source.get("refused"):
            by_code.setdefault(code, []).append(source)
    sentences = []
    for code, refused in by_code.items():
        named = f"{_unknown(len(refused))}: " + "; ".join(
            _unread_phrase(source) for source in refused
        )
        if code == "request_invalid":
            sentences.append(f"The documentation read refused as an invalid request, {named}.")
        elif code == NOT_READABLE:
            sentences.append(f"Not read, not a source the documentation read accepts, {named}.")
        elif code == "capability_unavailable":
            sentences.append(f"Unavailable on this deployment, {named}.")
        else:
            sentences.append(f"Could not be read ({code}), {named}.")
    return " ".join(sentences) or None


def unlisted_sentence(shown: Sequence[Mapping[str, Any]]) -> str | None:
    """The named publishers the catalogue groups no datasets under, or `None`.
    The catalogue groups datasets by the publisher DFO reads them from, so a
    publisher whose data DFO holds through another one has none of its own. The
    catalogue never proves a publisher's absence, so the sentence says DFO may
    still hold its data."""
    unlisted = [
        f"{source['label']} [{source['ref']}]" for source in shown if source.get("unlisted")
    ]
    if not unlisted:
        return None
    their = "its" if len(unlisted) == 1 else "their"
    return (
        f"The catalogue groups no datasets under {'; '.join(unlisted)}; DFO may hold "
        f"{their} data through another publisher."
    )


def catalogue_tail(shown: Sequence[Mapping[str, Any]], more: int, *, pointer: str) -> str:
    """What follows the sources a catalogue answer names: the ones unread, the
    ones refused, the publishers with no datasets, how many more were named and
    left unread, then `pointer`. The summaries name no tool, so `pointer`, the
    caller's own wording, is where a reader learns to read a full document."""
    sentences = [
        sentence
        for sentence in (
            unread_sentence(shown),
            refused_sentence(shown),
            unlisted_sentence(shown),
            more_sentence(more),
        )
        if sentence
    ]
    return " ".join([*sentences, pointer])


def _unread_phrase(source: Mapping[str, Any]) -> str:
    named = f"{source['label']} [{source['ref']}]"
    kind = source.get("kind")
    if kind in DOCUMENTED_SOURCE_KINDS:
        return f"the documentation of {named}"
    if kind == PUBLISHER_SOURCE_KIND:
        return f"the datasets listed under {named}"
    return named


def more_sentence(more: int) -> str | None:
    """How many named sources past the shown ones went unread, or `None`."""
    if not more:
        return None
    return f"The question named {more} more {'source' if more == 1 else 'sources'}, not read here."


def _named_sentence(envelope: Mapping[str, Any], *, with_sources: bool) -> str:
    """` It named ...`, the confirmed country and, `with_sources`, the labels of the
    sources the scope names; `""` when it names none."""
    names = []
    if (place := _scope_place(envelope)) is not None:
        names.append(place["label"])
    if with_sources:
        sources = scope_sources(envelope)
        names.extend(source["label"] for source in sources[:MAX_NAMED_SOURCES])
        if (left := len(sources) - MAX_NAMED_SOURCES) > 0:
            names.append(f"{left} more the question named")
    return f" It named {', '.join(names)}." if names else ""


def _render_answer_kind(
    envelope: Mapping[str, Any],
    kind: str,
    *,
    sources_pointer: str,
    documents: Mapping[str, str],
    refused: Mapping[str, str],
) -> str:
    """What a `catalogue` or `declined` answer means, stated as search's own
    reading of the question: it names no part to retrieve, so a model
    chooses what to do with that. A catalogue answer that names sources
    carries each one's documentation from `documents`. An unknown kind names
    itself."""
    if kind == "catalogue":
        return _render_catalogue(
            envelope,
            named=_named_sentence(envelope, with_sources=False),
            sources_pointer=sources_pointer,
            documents=documents,
            refused=refused,
        )
    if kind == "declined":
        named = _named_sentence(envelope, with_sources=True)
        reason = envelope.get("reason")
        if reason == "out_of_scope":
            why = "it is not about data DFO holds"
        elif reason == "requires_analysis":
            why = "it asks for a judgement and names no data to show"
        else:
            why = f"reason {reason!r}"
        return f"Search declined this question: {why}; it resolved no parts.{named}"
    return f"Search answered with kind {kind!r}, which this service does not know; it carries no parts."


def _render_catalogue(
    envelope: Mapping[str, Any],
    *,
    named: str,
    sources_pointer: str,
    documents: Mapping[str, str],
    refused: Mapping[str, str],
) -> str:
    """A catalogue answer: the question asked what DFO holds, from the sources
    it named when it named any, each followed by its documentation or, for a
    publisher, its datasets (`named_sources`), then the ones nothing could be
    read for."""
    shown, more = named_sources(envelope, documents, refused)
    if not shown:
        return (
            f"Search read this question as asking what data DFO holds, so it resolved no "
            f"parts.{named} {sources_pointer}"
        )
    holding = holding_sentence(shown)
    opening = (
        f"{holding} Search read the question as asking {holding_question(shown, more)}"
        if holding
        else "Search read the question as asking " + holding_question(shown, more, subject="DFO")
    )
    blocks = [f"{opening}, so it resolved no parts.{named}"]
    blocks.extend(
        source.get("documentation") or source["datasets"]
        for source in shown
        if "documentation" in source or "datasets" in source
    )
    blocks.append(catalogue_tail(shown, more, pointer=sources_pointer))
    return "\n\n".join(blocks)


def _diagnostics_warnings(envelope: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    diagnostics = envelope.get("diagnostics") or {}
    return list(diagnostics.get("warnings") or [])


def _part_warnings(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    warnings = list(part.get("warnings") or [])
    if _is_refusal(part):
        # A caller-input warning explains the refusal beside it; anything
        # else is a note from an earlier step of the same request's
        # pipeline and does not belong to this part's own refusal.
        warnings = [
            warning for warning in warnings if warning.get("code") in _CALLER_INPUT_WARNING_CODES
        ]
    return warnings


def _is_refusal(part: Mapping[str, Any]) -> bool:
    """Whether `part` refused the ask: `unsupported`, or `no_data` that never resolved it."""
    status = part.get("status")
    if status == "unsupported":
        return True
    return status == "no_data" and (part.get("no_data") or {}).get("category") == "unresolved"


def _warning_line(warning: Mapping[str, Any]) -> str:
    message = warning.get("message", "")
    spec_id = warning.get("spec_id")
    return f"[{spec_id}] {message}" if spec_id is not None else message
