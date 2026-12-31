"""Read a `/v2` answer into the search digest's entries.

`collect_v2(answer)` fills `data_mcp.search.digest.DigestEntries`, which `render`
writes. It reads only members of the contract's `Answer` schema, at the homes dfo-apis's
consumer-equality register gives each member the digest reads:

- A part's variable is its `question`; its body follows its `status`.
- A definite part's spec is its `dataset.id` and `sentence`. Its served years are
  `coverage.from` to `coverage.to` where `coverage.kind` is `exact`. They equal the years
  asked when the request named a closed range of years (`years_asked`) and the part states
  no `year_unavailable` departure about `when:`. Any other ask (an open range, `latest`,
  or no time) leaves the served years to name, as v1's digest names them. Its confidence reads
  from a `loose_match` warning: `LOOSE` with one, `CLOSE` without, since v2 turns the v1
  grade into that flag. A spec whose figures are withheld (`WITHHELD_CODES`) reads no `CLOSE`.
- A part's references are its `names`; its `tokens` are the sentence's words, read only
  for the series a no-data part names without a dataset (`_near_series`). A spec's measure is the label of its `measure` name; its publisher codes are
  its `code` names. The measure choice is that label and the `measure` alternatives.
- Held-back runs are `coverage.held_back_runs`, kept as v1 keeps its coverage's runs; a
  run's source name is its source node's label among the part's names, and the answer
  states no reported share.
- Scope choices are the `scope` alternatives of each axis with an `active` option, but
  `source`, whose alternatives are the part's sources. An option offered for some years
  only carries them.
- Candidates are `candidates[].dataset.id` and `sentence`, counted by `candidates_total`.
- A no-data part's message is `refusal.detail`, its reason `refusal.code`, its checked
  count `refusal.params.elected_count`, why it has no series
  `common.mcp.search_gap.part_gap` of its refusal and warnings, its unbound qualifiers the `measure_not_applied`
  and `measure_not_recognised` departures, its nearby readings the `nearest` alternatives
  and the `alternate` its heading names, and its flagged match the part's `sentence`, `dataset` and entity names, the
  places and recipients before the providers, as v1 lists a reading's entities. A group the
  part reads as its members (the `member_of` of its member names) is listed as those members
  only.
  A part with neither a dataset nor a nearby reading reads the sentences of its heading
  that `refusal.detail` does not hold, such as the closest series.
- An unsupported part reads `refusal.code`, `detail` and `pointer`.
- Ambiguous entities are the `node`s the refusal's `edit` alternatives set on an entity,
  grouped by the entity's position in the ask, each with the alternative's label. Only a
  position whose node differs across the alternatives is ambiguous: the alternatives echo
  an entity the caller pinned with the same node each time.
- The sources the question named are its `source` names whose origin is `asked` or
  `excluded`, each with its words; the answer gives no other label for them.
- Departures print their `detail`; warnings their `detail`, filtered for a model as v1's
  are. A warning concerns the part it sits on. The answer's own `warnings` are the trailer.
- Skills are the answer's `guides`, listed by id.

The digest holds no entry for what the answer does not state: facet value lines (route 7
`GET /v2/datasets/{id}/options` serves them), dropped scope entries (their departures
name an option id with no label), ambiguous source wordings, and the no-data gate.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from common.apis.held_back import HeldBack, reaches_left_out
from common.mcp.search_gap import part_gap
from common.mcp.warning_audience import WITHHELD_CODES, for_model, split_withheld, warning_code

from data_mcp.search.digest import (
    _DIRECTION_DISCARDED,
    _DISCLOSED_BY,
    CANDIDATE_CAP,
    CHOICE_AXIS_LEADS,
    NEAREST_REAL_CAP,
    AmbiguousEntity,
    CandidatesEntry,
    DefiniteEntry,
    DepartureEntry,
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
# The name kinds that name an entity, and the flow side of the two that sit on one.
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
    years_asked: Sequence[bool] | None = None,
) -> DigestEntries:
    """Read a `/v2` answer into the entries the digest shows. `years_asked` says, per part
    in order, whether the request named a closed range of years; a part it does not cover,
    or every part when it is `None`, counts as asked."""
    parts = answer.get("parts") or []
    asked = list(years_asked or ())
    return DigestEntries(
        parts=tuple(
            _part(part, years_asked=asked[index] if index < len(asked) else True)
            for index, part in enumerate(parts)
        ),
        answered=_answered_line(parts) if answer.get("status") == "mixed" else None,
        skills=tuple(SkillEntry(guide) for guide in _shown_guides(answer)),
        warnings=_warnings(for_model(answer.get("warnings") or [])),
    )


def _shown_guides(answer: Mapping[str, Any]) -> list[str]:
    """The answer's guides that a part names in its `guides`, in part order, each part's
    most specific first, as v1 lists the skills the shown specs name."""
    held = {str(guide) for guide in answer.get("guides") or []}
    named: dict[str, None] = {}
    for part in answer.get("parts") or []:
        for guide in part.get("guides") or []:
            if str(guide) in held:
                named.setdefault(str(guide), None)
    return list(named)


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
    own, _ = split_withheld(part.get("warnings") or [], offered_by(part))
    listed = [w for w in own if w.get("code") not in _NOT_LISTED]
    warnings = for_model(listed, refused=refused)
    warned = {code for w in warnings if (code := w.get("code"))}
    departures = [] if refused else list(part.get("departures") or [])
    question = part.get("question")
    return PartEntry(
        variable_text=str(question) if question else None,
        body=_body(part, years_asked=years_asked),
        sources=tuple(
            SourceAsked(
                text=str(n.get("label")),
                excluded=n.get("origin") == "excluded",
                ref=n.get("node"),
                label=None,
            )
            for n in _names(part, "source")
            if n.get("origin") in ("asked", "excluded")
        ),
        departures=tuple(
            DepartureEntry(str(d["code"]), str(d["detail"]))
            for d in departures
            if d.get("code")
            and d.get("detail")
            and not _DISCLOSED_BY.get(d["code"], frozenset()) & warned
        ),
        warnings=_warnings(warnings, labels=_alternative_labels(part)),
        discarded_places=tuple(
            str(d["asked"])
            for d in part.get("departures") or []
            if d.get("code") == _DIRECTION_DISCARDED and d.get("asked")
        ),
    )


def offered_by(part: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every entry the part offers in place of one dataset: its candidates, or a no-data
    part's readings with data, its `nearest` alternatives and the `alternate` its heading
    names."""
    if part.get("status") == "candidates":
        return list(part.get("candidates") or [])
    if part.get("status") == "no_data":
        # dfo-apis lists an `alternate` whose provider and recipient do not match the
        # question, and only leaves it out of the heading. This check can go once the pinned
        # dfo-apis leaves such an alternate out of `alternatives`.
        relations = {"nearest", "alternate"} if _near_series(part) else {"nearest"}
        return [a for a in part.get("alternatives") or [] if a.get("relation") in relations]
    return []


def withheld_text(warning: Mapping[str, Any] | None) -> str | None:
    """Search's sentence for leaving out a dataset's figures, else its code."""
    return str(warning.get("detail") or warning.get("code")) if warning else None


def open_name(part: Mapping[str, Any]) -> str | None:
    """The sentence saying which name in the question has several meanings, where the part's
    candidates are those meanings: which one is meant is for a person to say."""
    offered = part.get("candidates") or ()
    if part.get("status") != "candidates" or not any(
        candidate.get("reason") == "name_ambiguous" for candidate in offered
    ):
        return None
    return str(part.get("sentence") or "A name in the question has several meanings.")


def _body(part: Mapping[str, Any], *, years_asked: bool) -> PartBody:
    status = part.get("status")
    if status == "definite":
        return _definite(part, years_asked=years_asked)
    if status == "candidates":
        candidates = offered_by(part)
        _, withheld = split_withheld(part.get("warnings") or [], candidates)
        total = part.get("candidates_total")
        return CandidatesEntry(
            specs=tuple(
                _candidate(c, w) for c, w in zip(candidates[:CANDIDATE_CAP], withheld, strict=False)
            ),
            matched=total if isinstance(total, int) else len(candidates),
            truncated=isinstance(total, int) and total > len(candidates),
            open_name=open_name(part),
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


def _confidence(warnings: Sequence[Mapping[str, Any]], *, withheld: str | None) -> str | None:
    if any(w.get("code") == _LOOSE_MATCH for w in warnings):
        return LOOSE
    return None if withheld else CLOSE


def _names(part: Mapping[str, Any], kind: str) -> list[Mapping[str, Any]]:
    """The part's names of `kind`, in order."""
    return [n for n in part.get("names") or [] if n.get("kind") == kind]


def _measured_property(part: Mapping[str, Any]) -> str | None:
    """The node of the part's `measure` name: the measured property of its shape."""
    return next((str(n["node"]) for n in _names(part, "measure") if n.get("node")), None)


def _measure(part: Mapping[str, Any]) -> MeasureEntry:
    label = next((str(n["label"]) for n in _names(part, "measure") if n.get("label")), None)
    return MeasureEntry(
        label=label,
        source_codes=tuple(
            SourceCode(str(n["text"])) for n in _names(part, "code") if n.get("text")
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
    _, (stated,) = split_withheld([], [part])
    withheld = withheld_text(stated)
    spec = SpecSummary(
        spec_id=str((part.get("dataset") or {}).get("id") or ""),
        sentence=str(part.get("sentence") or ""),
        confidence=_confidence(part.get("warnings") or [], withheld=withheld),
        served=served,
        served_is_asked=served is not None and years_asked and _served_is_asked(part),
        has_data=True,
        measure=measure,
        withheld=withheld,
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
        measure_choice=MeasureChoiceEntry(measure.label, siblings, _measured_property(part))
        if measure.label and siblings
        else None,
        scope_choices=_scope_choices(alternatives),
        # The warning names the series and does not say which of the facets varies.
        per_series_axes=("unit", "provenance", "measurementMethod") if per_series else (),
        held_back=_held_back(part, years_asked=years_asked),
    )


def _held_back(part: Mapping[str, Any], *, years_asked: bool) -> tuple[HeldBack, ...]:
    """The runs of `coverage.held_back_runs` the digest states, as v1 states its coverage's
    `held_back`: every served run, ending where the served years end inside it, and each
    left-out run the served years reach (`reaches_left_out`). Beside a closed range of years
    the part served as asked, only the runs within that range. A run that states no
    source name takes the label of the part's `source` name for its node; the answer states no
    reported share."""
    coverage = part.get("coverage") or {}
    first, last = coverage.get("from"), coverage.get("to")
    last = last if isinstance(last, int) else None
    # The closed range the part served as asked. Where the years asked differ from those
    # served, the answer states them in words only, so every run the served years reach stays.
    asked = (
        (first, last)
        if years_asked and isinstance(first, int) and last is not None and _served_is_asked(part)
        else None
    )
    labels = {
        str(n["node"]): str(n["label"])
        for n in _names(part, "source")
        if n.get("node") and n.get("label")
    }
    runs = []
    for run in coverage.get("held_back_runs") or []:
        served = run.get("served") is True
        start, end = int(run["start_year"]), int(run["end_year"])
        if not served and not reaches_left_out(start, last_year=last):
            continue
        if asked is not None and not (start <= asked[1] and end >= asked[0]):
            continue
        if served and last is not None and start <= last < end:
            end = last
        source = str(run["source"])
        runs.append(
            HeldBack(
                kind="partial" if run.get("partial") else "projected",
                served=served,
                source=source,
                source_name=run.get("source_name") or labels.get(source),
                start_year=start,
                end_year=end,
            )
        )
    return tuple(runs)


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
    dataset: Mapping[str, Any] | None,
    sentence: object,
    confidence: str | None = None,
    *,
    withheld: str | None = None,
) -> SpecSummary:
    return SpecSummary(
        spec_id=str((dataset or {}).get("id") or ""),
        sentence=str(sentence or ""),
        confidence=confidence,
        served=None,
        served_is_asked=False,
        has_data=True,
        measure=MeasureEntry(),
        withheld=withheld,
    )


def _candidate(candidate: Mapping[str, Any], withheld: Mapping[str, Any] | None) -> SpecSummary:
    stated = withheld_text(withheld)
    return _summary(
        candidate.get("dataset"),
        candidate.get("sentence"),
        _confidence(candidate.get("warnings") or [], withheld=stated),
        withheld=stated,
    )


# The space after a sentence's end.
_BETWEEN_SENTENCES = re.compile(r"(?<=[.?!])\s+")


def _near_series(part: Mapping[str, Any]) -> str | None:
    """The sentences of the part's heading that `refusal.detail` does not hold, or `None`
    where it holds them all. The heading is the text of the `heading` tokens, so the
    departures, which the digest prints apart, are left out."""
    detail = str((part.get("refusal") or {}).get("detail") or "")
    heading = "".join(
        str(t.get("text") or "") for t in part.get("tokens") or [] if t.get("segment") == "heading"
    )
    said = [s for s in _BETWEEN_SENTENCES.split(heading.strip()) if s not in detail]
    return " ".join(said) or None


def _no_data(part: Mapping[str, Any]) -> NoDataEntry:
    refusal = part.get("refusal") or {}
    code = refusal.get("code")
    elected = (refusal.get("params") or {}).get("elected_count")
    nearest = offered_by(part)
    _, withheld = split_withheld(part.get("warnings") or [], nearest)
    sentence = part.get("sentence")
    dataset = (part.get("dataset") or {}).get("id")
    # A group the part reads as its members is listed as those members, as v1 lists them.
    expanded = {n["member_of"] for n in part.get("names") or [] if n.get("member_of")}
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
        gap=part_gap(code, [warning_code(w) for w in part.get("warnings") or []]),
        nearest=tuple(
            NearbyEntry(
                _summary(a.get("dataset"), a.get("sentence"), withheld=withheld_text(w)),
                str(axis) if (axis := a.get("axis")) else None,
                other_measure=a.get("relation") == "alternate",
            )
            for a, w in zip(nearest[:NEAREST_REAL_CAP], withheld, strict=False)
        ),
        flagged=FlaggedMatch(
            str(dataset),
            str(sentence),
            tuple(
                NamedEntity(str(n["label"]), _SIDES.get(str(n.get("kind"))))
                for n in sorted(part.get("names") or [], key=lambda n: n.get("kind") == "provider")
                if n.get("kind") in _ENTITY_KINDS
                and n.get("node")
                and n.get("label")
                and n["node"] not in expanded
            ),
        )
        if sentence and dataset
        else None,
        near_series=None if dataset or nearest else _near_series(part),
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


def _alternative_labels(part: Mapping[str, Any]) -> dict[str, str]:
    """The label of each dataset the part's alternatives name, by dataset id."""
    return {
        str(a["dataset"]["id"]): str(a["label"])
        for a in part.get("alternatives") or []
        if (a.get("dataset") or {}).get("id") and a.get("label")
    }


def _warnings(
    warnings: Sequence[Mapping[str, Any]], *, labels: Mapping[str, str] | None = None
) -> tuple[WarningEntry, ...]:
    """The warnings as entries. A v2 warning sits on the part it concerns, so it names no
    other spec, save one that a dataset's figures are withheld (`WITHHELD_CODES`): it names
    that dataset, by its label in `labels` where it has one."""

    def named(warning: Mapping[str, Any]) -> str | None:
        dataset = (warning.get("dataset") or {}).get("id")
        if not dataset or warning.get("code") not in WITHHELD_CODES:
            return None
        return (labels or {}).get(dataset, dataset)

    return tuple(
        WarningEntry(
            message=str(w.get("detail") or ""),
            code=str(code) if (code := w.get("code")) else None,
            spec_id=named(w),
        )
        for w in warnings
    )
