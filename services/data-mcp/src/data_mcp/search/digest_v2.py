"""Read a `/v2` answer into the search digest's entries.

`collect_v2(answer)` fills the same `data_mcp.search.digest.DigestEntries` that
`collect(envelope)` fills from a v1 resolve envelope, so `render` writes both. It reads
only members of the contract's `Answer` schema, at the homes dfo-apis's consumer-equality
register gives each v1 member the digest reads:

- A part's variable is its `question`; its body follows its `status`.
- A definite part's spec is its `dataset.id` and `sentence`. Its served years are
  `coverage.from` to `coverage.to` where `coverage.kind` is `exact`. They equal the years
  asked when the request gave a `time` (`years_asked`) and the part states no
  `year_unavailable` departure about `when:`; an open bound is asked, so a range open at
  one end reads as asked. A request with no `time` asked no years, so its digest names the
  served years, as v1's does. Its confidence reads
  from a `loose_match` warning: `LOOSE` with one, `CLOSE` without, since v2 turns the v1
  grade into that flag.
- A spec's measure is the text of the sentence's `measure` token; its publisher codes are
  the `code` tokens. The measure choice is that text and the `measure` alternatives.
- Scope choices are the `scope` alternatives of each axis with an `active` option, but
  `source`, whose alternatives are the part's sources. An option offered for some years
  only carries them.
- Candidates are `candidates[].dataset.id` and `sentence`, counted by `candidates_total`.
- A no-data part's message is `refusal.detail`, its reason `refusal.code`, its checked
  count `refusal.params.elected_count`, its unbound qualifiers the `measure_not_applied`
  and `measure_not_recognised` departures, its nearby readings the `nearest` alternatives,
  and its flagged match the part's `sentence`, `dataset` and entity tokens.
- An unsupported part reads `refusal.code`, `detail` and `pointer`.
- Ambiguous entities are the `node`s the refusal's `edit` alternatives set on an entity,
  grouped by the entity's position in the ask, each with the alternative's label. Only a
  position whose node differs across the alternatives is ambiguous: the alternatives echo
  an entity the caller pinned with the same node each time.
- Departures print their `detail`; warnings their `detail`, filtered for a model as v1's
  are. A part's warning names the part's dataset. The answer's own `warnings` are the trailer.
- Skills are the answer's `guides`. Their descriptions come from the skills routes,
  which do not depend on the answer: pass them as `skill_descriptions`.

Entries whose v1 member another route serves stay empty: the facet value lines (route 7
`GET /v2/datasets/{id}/options`), and the varying axes, which read the bound slots
(`ResolvedSpec.slots`, route 6 `GET /v2/datasets/{id}`). Entries the answer states as
provisional prose or not at all stay empty too: held-back runs (`coverage.held_back` is a
list of phrases), dropped scope entries (their departures name an option id with no
label), ambiguous source wordings, and the no-data gate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from common.mcp.warning_audience import for_model

from data_mcp.search.answer import CANDIDATE_CAP, CHOICE_AXIS_LEADS, NEAREST_REAL_CAP
from data_mcp.search.digest import (
    _DIRECTION_DISCARDED,
    _DISCLOSED_BY,
    AmbiguousEntity,
    CandidatesEntry,
    DefiniteEntry,
    DigestEntries,
    EntityCandidate,
    FlaggedMatch,
    MeasureAlternative,
    MeasureChoiceEntry,
    MeasureEntry,
    NamedEntity,
    NearbyEntry,
    NoDataEntry,
    PartBody,
    PartEntry,
    ScopeChoiceEntry,
    ScopeOption,
    SkillEntry,
    SourceAsked,
    SourceCode,
    SpecSummary,
    UnboundQualifier,
    UnknownEntry,
    UnsupportedEntry,
    WarningEntry,
    YearSpan,
    _unsupported_field_name,
)

LOOSE = "loose"
"""The confidence a spec reads as when its part or candidate carries `loose_match`."""
CLOSE = "high"
"""The confidence a spec reads as when it carries none."""

_LOOSE_MATCH = "loose_match"
# The departure that says the served years differ from a bound the request states.
_WINDOW_DEPARTURE = ("year_unavailable", "when:")
# The departures that state a qualifier the answer could not apply; the second says the
# data records no such distinction.
_UNBOUND = "measure_not_applied"
_NO_VOCABULARY = "measure_not_recognised"
# The refusal codes of a no-data part whose ask resolved to nothing: the codes the register's
# `Unresolved.ask` row lists as unresolved.
_UNRESOLVED = frozenset(
    {
        "source_not_resolved",
        "source_ambiguous",
        "source_code_not_held",
        "source_code_ambiguous",
        "source_code_shares_variable",
        "entity_not_resolved",
        "entity_ambiguous",
        "entity_set_too_large",
        "entity_role_not_admitted",
        "variable_not_resolved",
        "role_not_resolved",
        "unit_not_resolved",
        "timed_out",
    }
)
_SOURCE_AXIS = "source"
# The token kinds that name an entity, and the flow side of the two that sit on one.
_ENTITY_KINDS = frozenset({"provider", "recipient", "place"})
_SIDES = {"provider": "origin", "recipient": "destination"}
# The role word an ambiguous entity prints under: the preposition the ask puts before the end.
_ROLE_WORDS = {"provider": "from", "recipient": "to"}
# Warnings v2 adds for v1 members the digest prints elsewhere: the confidence grade, the
# axis that varies by series, and the members of a group.
_NOT_LISTED = frozenset(
    {_LOOSE_MATCH, "unit_per_series", "members_left_out", "group_total_differs"}
)


def collect_v2(
    answer: Mapping[str, Any],
    *,
    skill_descriptions: Mapping[str, str] | None = None,
    years_asked: Sequence[bool] | None = None,
) -> DigestEntries:
    """Read a `/v2` answer into the entries the digest shows. `skill_descriptions` maps a
    guide id to its description, as the skills routes serve it. `years_asked` says, per part
    in order, whether the request gave a `time`; a part it does not cover, or every part
    when it is `None`, counts as asked."""
    parts = answer.get("parts") or []
    descriptions = skill_descriptions or {}
    asked = list(years_asked or ())
    return DigestEntries(
        parts=tuple(
            _part(part, years_asked=asked[index] if index < len(asked) else True)
            for index, part in enumerate(parts)
        ),
        answered=_answered_line(parts) if answer.get("status") == "mixed" else None,
        skills=tuple(
            SkillEntry(str(guide), descriptions.get(str(guide), ""))
            for guide in answer.get("guides") or []
        ),
        warnings=_warnings(for_model(answer.get("warnings") or [])),
    )


def _answered_line(parts: Sequence[Mapping[str, Any]]) -> str:
    """ "Answered N of M parts.": the parts that reached a dataset or a choice of them."""
    answered = sum(part.get("status") in ("definite", "candidates") for part in parts)
    return f"Answered {answered} of {len(parts)} parts."


def part_refused(part: Mapping[str, Any]) -> bool:
    """Whether the part refused the ask: unsupported, or no data for an unresolved ask."""
    status = part.get("status")
    code = (part.get("refusal") or {}).get("code")
    return status == "unsupported" or (status == "no_data" and code in _UNRESOLVED)


def _part(part: Mapping[str, Any], *, years_asked: bool) -> PartEntry:
    refused = part_refused(part)
    listed = [w for w in part.get("warnings") or [] if w.get("code") not in _NOT_LISTED]
    warnings = for_model(listed, refused=refused)
    warned = {code for w in warnings if (code := w.get("code"))}
    departures = [] if refused else list(part.get("departures") or [])
    question = part.get("question")
    return PartEntry(
        variable_text=str(question) if question else None,
        body=_body(part, years_asked=years_asked),
        sources=tuple(
            SourceAsked(text=str(t.get("text")), excluded=True, ref=t.get("node"), label=None)
            for t in _tokens(part, "source")
            if t.get("origin") == "excluded"
        ),
        departures=tuple(
            str(d["detail"])
            for d in departures
            if d.get("code")
            and d.get("detail")
            and not _DISCLOSED_BY.get(d["code"], frozenset()) & warned
        ),
        warnings=_warnings(warnings, spec_id=(part.get("dataset") or {}).get("id")),
        discarded_places=tuple(
            str(d["asked"])
            for d in part.get("departures") or []
            if d.get("code") == _DIRECTION_DISCARDED and d.get("asked")
        ),
    )


def _body(part: Mapping[str, Any], *, years_asked: bool) -> PartBody:
    status = part.get("status")
    if status == "definite":
        return _definite(part, years_asked=years_asked)
    if status == "candidates":
        candidates = part.get("candidates") or []
        total = part.get("candidates_total")
        return CandidatesEntry(
            specs=tuple(_candidate(c) for c in candidates[:CANDIDATE_CAP]),
            matched=total if isinstance(total, int) else len(candidates),
            truncated=isinstance(total, int) and total > len(candidates),
        )
    if status == "no_data":
        return _no_data(part)
    if status == "unsupported":
        refusal = part.get("refusal") or {}
        code = refusal.get("code")
        return UnsupportedEntry(
            code=str(code) if code else None,
            detail=str(refusal.get("detail") or ""),
            field=_unsupported_field_name(str(refusal.get("pointer") or "")),
        )
    return UnknownEntry(status)


def _confidence(warnings: Sequence[Mapping[str, Any]]) -> str:
    return LOOSE if any(w.get("code") == _LOOSE_MATCH for w in warnings) else CLOSE


def _tokens(part: Mapping[str, Any], kind: str) -> list[Mapping[str, Any]]:
    return [t for t in part.get("tokens") or [] if t.get("kind") == kind]


def _measure(part: Mapping[str, Any]) -> MeasureEntry:
    label = next((str(t["text"]) for t in _tokens(part, "measure") if t.get("text")), None)
    return MeasureEntry(
        label=label,
        source_codes=tuple(
            SourceCode(str(t["text"])) for t in _tokens(part, "code") if t.get("text")
        ),
    )


def _served(part: Mapping[str, Any]) -> YearSpan | None:
    """The years an exact coverage serves, `(from, to)`; None for one that is not exact."""
    coverage = part.get("coverage") or {}
    if coverage.get("kind") != "exact":
        return None
    return coverage.get("from"), coverage.get("to")


def _served_is_asked(part: Mapping[str, Any]) -> bool:
    return not any(
        (d.get("code"), d.get("about")) == _WINDOW_DEPARTURE for d in part.get("departures") or []
    )


def _definite(part: Mapping[str, Any], *, years_asked: bool) -> DefiniteEntry:
    served = _served(part)
    alternatives = part.get("alternatives") or []
    measure = _measure(part)
    spec = SpecSummary(
        spec_id=str((part.get("dataset") or {}).get("id") or ""),
        sentence=str(part.get("sentence") or ""),
        confidence=_confidence(part.get("warnings") or []),
        served=served,
        served_is_asked=served is not None and years_asked and _served_is_asked(part),
        has_data=True,
        measure=measure,
    )
    siblings = tuple(
        MeasureAlternative(str(a["dataset"]["id"]), str(a["label"]), str(a["axis"]))
        for a in alternatives
        if a.get("relation") == "measure"
        and (a.get("dataset") or {}).get("id")
        and a.get("label")
        and a.get("axis") in CHOICE_AXIS_LEADS
    )
    per_series = any(w.get("code") == "unit_per_series" for w in part.get("warnings") or [])
    return DefiniteEntry(
        spec=spec,
        measure_choice=MeasureChoiceEntry(measure.label, siblings)
        if measure.label and siblings
        else None,
        scope_choices=_scope_choices(alternatives),
        per_series_axes=("unit",) if per_series else (),
    )


def _scope_choices(alternatives: Sequence[Mapping[str, Any]]) -> tuple[ScopeChoiceEntry, ...]:
    """One choice per `scope` axis with an active option, holding the available others."""
    by_axis: dict[str, list[Mapping[str, Any]]] = {}
    for a in alternatives:
        axis = a.get("axis")
        if a.get("relation") == "scope" and axis and axis != _SOURCE_AXIS:
            by_axis.setdefault(str(axis), []).append(a)
    choices = []
    for axis, options in by_axis.items():
        active = next((o for o in options if o.get("active")), None)
        if active is None:
            continue
        others = tuple(
            ScopeOption(
                str(o.get("label")),
                tuple((span[0], span[1]) for span in o.get("years") or ()),
            )
            for o in options
            if not o.get("active") and o.get("available")
        )
        choices.append(ScopeChoiceEntry(axis, str(active.get("label")), others))
    return tuple(choices)


def _summary(
    dataset: Mapping[str, Any] | None, sentence: object, confidence: str | None = None
) -> SpecSummary:
    return SpecSummary(
        spec_id=str((dataset or {}).get("id") or ""),
        sentence=str(sentence or ""),
        confidence=confidence,
        served=None,
        served_is_asked=False,
        has_data=True,
        measure=MeasureEntry(),
    )


def _candidate(candidate: Mapping[str, Any]) -> SpecSummary:
    return _summary(
        candidate.get("dataset"),
        candidate.get("sentence"),
        _confidence(candidate.get("warnings") or []),
    )


def _no_data(part: Mapping[str, Any]) -> NoDataEntry:
    refusal = part.get("refusal") or {}
    code = refusal.get("code")
    elected = (refusal.get("params") or {}).get("elected_count")
    nearest = [a for a in part.get("alternatives") or [] if a.get("relation") == "nearest"]
    sentence = part.get("sentence")
    dataset = (part.get("dataset") or {}).get("id")
    return NoDataEntry(
        message=str(refusal.get("detail") or "") or None,
        ambiguous_entities=_ambiguous_entities(refusal),
        unresolved=code in _UNRESOLVED,
        reason=str(code) if code else None,
        unbound_qualifiers=tuple(
            UnboundQualifier(str(d["asked"]), d.get("code") == _NO_VOCABULARY)
            for d in part.get("departures") or []
            if d.get("code") in (_UNBOUND, _NO_VOCABULARY) and d.get("asked")
        ),
        checked=elected if isinstance(elected, int) and not isinstance(elected, bool) else 0,
        nearest=tuple(
            NearbyEntry(
                _summary(a.get("dataset"), a.get("sentence")),
                str(axis) if (axis := a.get("axis")) else None,
            )
            for a in nearest[:NEAREST_REAL_CAP]
        ),
        flagged=FlaggedMatch(
            str(dataset),
            str(sentence),
            tuple(
                NamedEntity(str(t["text"]), _SIDES.get(str(t.get("kind"))))
                for t in part.get("tokens") or []
                if t.get("kind") in _ENTITY_KINDS and t.get("node") and t.get("text")
            ),
        )
        if sentence and dataset
        else None,
    )


def _ambiguous_entities(refusal: Mapping[str, Any]) -> tuple[AmbiguousEntity, ...]:
    """The entity wordings the refusal's edit alternatives each read one way.

    An edit alternative is one reading of the ask: it sets `node` on the entity that was
    ambiguous and labels the reading. A wording is the entity's position in the ask, so
    two ends sharing a text stay two; its candidates are the distinct nodes in
    alternative order. A position that holds one node in every alternative is an entity the
    caller pinned, which the alternatives echo, so it is left out.
    """
    groups: dict[tuple[int, int], tuple[str, str | None, dict[str, str]]] = {}
    for alternative in refusal.get("alternatives") or []:
        if alternative.get("relation") != "edit":
            continue
        for p, ask_part in enumerate((alternative.get("ask") or {}).get("parts") or []):
            for e, entity in enumerate(ask_part.get("entities") or []):
                node = entity.get("node")
                if not node or not entity.get("text"):
                    continue
                _, _, nodes = groups.setdefault(
                    (p, e), (str(entity["text"]), _ROLE_WORDS.get(str(entity.get("role"))), {})
                )
                nodes.setdefault(str(node), str(alternative.get("label") or node))
    return tuple(
        AmbiguousEntity(
            text=text,
            role=role,
            candidates=tuple(
                EntityCandidate(label, node) for node, label in list(nodes.items())[:CANDIDATE_CAP]
            ),
            more=max(len(nodes) - CANDIDATE_CAP, 0),
        )
        for text, role, nodes in groups.values()
        if len(nodes) > 1
    )


def _warnings(
    warnings: Sequence[Mapping[str, Any]], *, spec_id: object = None
) -> tuple[WarningEntry, ...]:
    """The warnings as entries, each on the dataset of the part it sits on."""
    return tuple(
        WarningEntry(
            message=str(w.get("detail") or ""),
            code=str(code) if (code := w.get("code")) else None,
            spec_id=str(spec_id) if spec_id else None,
        )
        for w in warnings
    )
