"""The search answer: `render_answer` and the source and scope readings it is built from."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from common.mcp.skills import skill_ids_named_by
from common.mcp.warning_audience import for_model, withheld_codes

from data_mcp.search.scope import REASON_COPY

# Up to two nearest-real suggestions are ever rendered on a no_data part,
# matching the engine's own cap on how many it returns.
NEAREST_REAL_CAP = 2

# Up to six candidates are ever rendered on a candidates part, matching the
# door's own ceiling on how many it returns. The full list stays in the
# result's `_meta` envelope; only the model-facing surface is bounded.
CANDIDATE_CAP = 6

# A sibling measure's `axis` and the words that introduce it on a definite
# block's measure choice line, in the order the line names them.
CHOICE_AXIS_LEADS: dict[str, str] = {"what": "other counts", "unit": "other prices"}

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


def render_answer(envelope: Mapping[str, Any]) -> dict[str, Any]:
    """The small model-facing answer, what `render_digest` names as data.

    `structuredContent` carries this and nothing else of the envelope, since
    a host may hand it to the model whole. Per part it holds the part's
    `label` (its `variable_text`), its `status`, the `specs` a model can pass
    to `get_data` (a definite part's spec, the candidates shown, or the
    nearest real specs a `no_data` part suggests, capped exactly as the digest
    caps them), and the part's own `warnings` when it has any. The envelope's
    `status`, the ids of the skills the digest lists, and
    its diagnostics warnings sit beside `parts`. A spec is its
    `spec_id`, its rendered sentence as `label`, and the facts the digest's
    measure line states (`measure`); a definite part's spec adds the
    elected measure and its siblings (`measure_choice`), each scope
    choice Search settled (`scope_choices`) and each scope entry it left
    out (`dropped_scope_entries`). A `no_data` part's flagged
    match is left out, since the digest names it as a reason for the refusal
    and it is no spec to retrieve.
    """
    kind = answer_kind(envelope)
    if kind != "resolution":
        answer: dict[str, Any] = {"kind": kind, "status": None, "parts": []}
        scope: dict[str, Any] = {}
        if (place := scope_place(envelope)) is not None:
            scope["place"] = place
        if sources := scope_sources(envelope):
            scope["sources"] = sources
        if scope:
            answer["scope"] = scope
        if kind == "declined":
            answer["reason"] = envelope.get("reason")
        warnings = diagnostics_warnings(envelope)
        if warnings:
            answer["warnings"] = [_answer_warning(warning) for warning in warnings]
        return answer
    answer = {
        "status": envelope.get("status"),
        "parts": [_answer_part(part) for part in envelope.get("parts") or []],
    }
    if "kind" in envelope:
        answer["kind"] = kind
    skill_ids = shown_skill_ids(envelope)
    if skill_ids:
        answer["skills"] = skill_ids
    warnings = diagnostics_warnings(envelope)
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
    warnings = part_warnings(part)
    if warnings:
        entry["warnings"] = [_answer_warning(warning) for warning in warnings]
    return entry


def shown_skill_ids(envelope: Mapping[str, Any]) -> list[str]:
    """The ids in `envelope`'s `skills` map that a spec the digest shows names, the
    first result's most specific first (`common.mcp.skills.skill_ids_named_by`): the
    specs under the digest's caps, and a no-data part's flagged match. A skill only an
    unshown spec, such as an equivalent reading, calls for is left out."""
    skills = envelope.get("skills") or {}
    specs = [
        spec
        for part in envelope.get("parts") or []
        for spec in [*_answer_specs(part), *_flagged(part)]
    ]
    return skill_ids_named_by(specs, skills) if skills else []


def _flagged(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """A no-data part's flagged match, which the digest shows beside its nearby specs."""
    flagged = (
        (part.get("no_data") or {}).get("flagged_match")
        if part.get("status") == "no_data"
        else None
    )
    return [flagged] if flagged else []


def _answer_specs(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The specs the digest offers for `part`, in the digest's order and under its caps."""
    status = part.get("status")
    if status == "definite":
        spec = part.get("spec")
        return [spec] if spec else []
    if status == "candidates":
        return list((part.get("candidates") or {}).get("specs") or [])[:CANDIDATE_CAP]
    if status == "no_data":
        return list((part.get("no_data") or {}).get("nearest_real") or [])[:NEAREST_REAL_CAP]
    return []


def _answer_spec(spec: Mapping[str, Any], *, definite: bool) -> dict[str, Any]:
    entry = {
        "spec_id": spec.get("spec_id"),
        "label": (spec.get("resolved") or {}).get("rendered_sentence"),
        **measure(spec),
    }
    if not definite:
        return entry
    entry.update(measure_choice(spec))
    if choices := scope_choices(spec):
        entry["scope_choices"] = choices
    if dropped := dropped_scope_entries(spec):
        entry["dropped_scope_entries"] = dropped
    return entry


def capitalised(text: str) -> str:
    """`text` with its first letter upper-case, for a sentence Search sent in lower case.
    The answer's warning messages and the digest's lines both state it."""
    return text[:1].upper() + text[1:]


def _answer_warning(warning: Mapping[str, Any]) -> dict[str, Any]:
    entry = {"code": warning.get("code"), "message": capitalised(str(warning.get("message", "")))}
    if warning.get("spec_id") is not None:
        entry["spec_id"] = warning["spec_id"]
    return entry


def measure(spec: Mapping[str, Any]) -> dict[str, Any]:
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


def measure_choice(spec: Mapping[str, Any]) -> dict[str, Any]:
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
        if spec_id and alternative_label and axis in CHOICE_AXIS_LEADS:
            alternatives.append({"spec_id": spec_id, "label": alternative_label, "axis": axis})
    if not isinstance(label, str) or not label or not alternatives:
        return {}
    return {"counted_as": label, "alternatives": alternatives}


def scope_choices(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each scope choice Search settled for `spec`, as data, in wire order.

    Reads `resolved.scope_choices.choices`. An entry is `{axis, provenance, active, other_options}`:
    `active` is the option in force as
    `{option_id, label}`, and `other_options` holds the options the
    caller could ask for instead, those whose availability is `available` or
    `partial`, each as `{option_id, label}`, a partial one adding the
    `[start, end]` spans of the years it covers as `years`. An unavailable
    option is left out. A choice missing its axis or its active option is left
    out. Empty when Search states no scope choice.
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
            _offered_option(option)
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


def _offered_option(option: Mapping[str, Any]) -> dict[str, Any]:
    """A scope option the caller could ask for, as `{option_id, label}`, with the
    `years` spans a partial option covers."""
    entry: dict[str, Any] = {
        "option_id": option["option_id"],
        "label": option.get("label") or option["option_id"],
    }
    availability = option.get("availability") or {}
    if availability.get("status") == "partial" and (years := availability.get("years")):
        entry["years"] = [list(span) for span in years]
    return entry


def dropped_scope_entries(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each entry Search left out of `spec`'s scope, as data, in wire order.

    Reads `resolved.scope_choices.dropped_entries`: an option the request's
    words asked for (`explicit`) or an earlier turn carried (`carried`) that
    the part does not serve. An entry is
    `{axis, requested, provenance, served, cause, reason}`: `requested` and `served` are
    `{option_id, label}`, `served` the option the axis's choice holds instead, or `None` when the
    part has no choice on that axis; `cause` is Search's code and `reason` it in words
    (`_dropped_cause_words`). An option the part's choice does not list is labelled by its id. An
    entry missing its axis or option is left out. Empty when Search dropped no entry.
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
    The code itself stays in the entry's `cause`.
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
        words = REASON_COPY["conflicts_with"]
    else:
        words = "Search could not apply it"
    spans = availability.get("years") or []
    if availability.get("status") == "partial" and spans:
        covered = ", ".join(f"{start} to {end}" for start, end in spans)
        words = f"{words} ({covered})"
    return words


def ambiguous_entities(part: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each entity wording a `no_data` part could not settle, as data, in wire order.

    Reads `no_data.ambiguous_entities`. An entry is `{text, role, candidates}`:
    `candidates` holds up to `CANDIDATE_CAP` places or parties the wording could
    mean, each `{label, dcid}`, and `more` counts the rest when there are any.
    `role` is the `role_text` of the row the part's options pin to a candidate,
    else the role of the sentence slot sharing the group's `entity_choice`, else
    `None`. An option settles the group its `entity_choice` names or, without
    one, every group its mentions name. Two groups can share a wording ("aid from
    Congo to Congo" asks "Congo" for each end), so a group is known by its index.
    Empty when the part names no ambiguous entity.
    """
    no_data = part.get("no_data") or {}
    options = no_data.get("options") or []
    sentence_plan = part.get("sentence_plan") or []
    entities: list[dict[str, Any]] = []
    for index, group in enumerate(no_data.get("ambiguous_entities") or []):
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
        entity: dict[str, Any] = {
            "text": text,
            "role": role,
            "candidates": [
                {"label": candidate.get("label"), "dcid": candidate.get("ref")}
                for candidate in candidates[:CANDIDATE_CAP]
            ],
        }
        if (more := len(candidates) - CANDIDATE_CAP) > 0:
            entity["more"] = more
        entities.append(entity)
    return entities


def _ambiguous_entity_role(options: list[Mapping[str, Any]], *, refs: set[Any]) -> str | None:
    """The one `role_text` on the rows `options` pin to a dcid in `refs`, or `None`
    when they state none or several."""
    roles = {
        entity.get("role_text")
        for option in options
        for data_part in (option.get("data_query") or {}).get("parts") or []
        for entity in data_part.get("entities") or []
        if entity.get("dcid") in refs and entity.get("role_text")
    }
    return roles.pop() if len(roles) == 1 else None


def answer_kind(envelope: Mapping[str, Any]) -> str:
    """The resolve answer's `kind`. A body with no `kind` predates the
    discriminator and is a resolution: the parts, as every body was."""
    return str(envelope.get("kind") or "resolution")


def scope_place(envelope: Mapping[str, Any]) -> dict[str, Any] | None:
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


def diagnostics_warnings(envelope: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every warning the envelope's diagnostics state, which the structured answer
    carries; `model_diagnostics_warnings` is what the digest shows."""
    diagnostics = envelope.get("diagnostics") or {}
    return list(diagnostics.get("warnings") or [])


def model_diagnostics_warnings(envelope: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The envelope's diagnostics warnings a model reads
    (`common.mcp.warning_audience.for_model`)."""
    return for_model(diagnostics_warnings(envelope))


def part_warnings(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every warning of `part`, which the structured answer carries; a refused part
    (`_is_refusal`) keeps only the codes that explain a refusal
    (`common.mcp.warning_audience.Rule.on_refusal`), since its other warnings
    belong to steps the refusal never reached."""
    warnings = list(part.get("warnings") or [])
    if _is_refusal(part):
        return for_model(warnings, refused=True)
    return warnings


def model_part_warnings(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The warnings of `part` a model reads (`common.mcp.warning_audience.for_model`)."""
    return for_model(part.get("warnings") or [], refused=_is_refusal(part))


def withheld_warning_codes(envelope: Mapping[str, Any]) -> list[str]:
    """The distinct codes of the envelope's warnings the digest leaves out, diagnostics
    first, then each part's, in first-seen order."""
    codes = dict.fromkeys(withheld_codes(diagnostics_warnings(envelope)))
    for part in envelope.get("parts") or []:
        refused = _is_refusal(part)
        codes.update(dict.fromkeys(withheld_codes(part.get("warnings") or [], refused=refused)))
    return list(codes)


def _is_refusal(part: Mapping[str, Any]) -> bool:
    """Whether `part` refused the ask: `unsupported`, or `no_data` that never resolved it."""
    status = part.get("status")
    if status == "unsupported":
        return True
    return status == "no_data" and (part.get("no_data") or {}).get("category") == "unresolved"
