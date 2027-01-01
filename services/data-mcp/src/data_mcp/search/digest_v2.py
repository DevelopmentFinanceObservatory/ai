"""Reads a `/v2` answer into the search digest's entries.

- The served years equal the years asked when the request named a closed range and the part states
  no `year_unavailable` departure about `when:`. Any other ask leaves the served years to name.
- A spec whose figures are withheld (`WITHHELD_CODES`) reads no `CLOSE`.
- A flagged match lists places and recipients before providers.

Facet value lines, dropped scope entries, ambiguous source wordings and the no-data gate have no
entry, since the answer does not state them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from common.apis.held_back import HeldBack, within_read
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
CLOSE = "high"
_LOOSE_MATCH = "loose_match"
# The departure that says the served years differ from a bound the request states.
_WINDOW_DEPARTURE = ("year_unavailable", "when:")
# The departures for a qualifier the answer could not apply. The second says the data records no
# such distinction.
_UNBOUND = "measure_not_applied"
_NO_VOCABULARY = "measure_not_recognised"
# Must match the codes dfo-apis' consumer-equality register lists as unresolved in its
# `Unresolved.ask` row.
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
_ENTITY_KINDS = frozenset({"provider", "recipient", "place"})
_SIDES = {"provider": "origin", "recipient": "destination"}
# The preposition the ask puts before the end.
_ROLE_WORDS = {"provider": "from", "recipient": "to"}
# Warnings for what the digest prints elsewhere.
_NOT_LISTED = frozenset(
    {_LOOSE_MATCH, "unit_per_series", "members_left_out", "group_total_differs"}
)


def collect_v2(
    answer: Mapping[str, Any],
    *,
    years_asked: Sequence[bool] | None = None,
) -> DigestEntries:
    """`years_asked` says, per part in order, whether the request named a closed range of years. A
    part it does not cover counts as asked.
    """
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
    """In part order, each part's most specific first."""
    held = {str(guide) for guide in answer.get("guides") or []}
    named: dict[str, None] = {}
    for part in answer.get("parts") or []:
        for guide in part.get("guides") or []:
            if str(guide) in held:
                named.setdefault(str(guide), None)
    return list(named)


def _answered_line(parts: Sequence[Mapping[str, Any]]) -> str:
    answered = sum(part.get("status") in ("definite", "candidates") for part in parts)
    return f"Answered {answered} of {len(parts)} parts."


def part_refused(part: Mapping[str, Any]) -> bool:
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
    """Its candidates, or a no-data part's readings with data."""
    if part.get("status") == "candidates":
        return list(part.get("candidates") or [])
    if part.get("status") == "no_data":
        # dfo-apis also lists an `alternate` whose provider and recipient do not match the question,
        # and only leaves it out of the heading. This check can go once the pinned dfo-apis leaves
        # it out of `alternatives`.
        relations = {"nearest", "alternate"} if _near_series(part) else {"nearest"}
        return [a for a in part.get("alternatives") or [] if a.get("relation") in relations]
    return []


def withheld_text(warning: Mapping[str, Any] | None) -> str | None:
    return str(warning.get("detail") or warning.get("code")) if warning else None


def open_name(part: Mapping[str, Any]) -> str | None:
    """Set where the part's candidates are the meanings of one name, which a person has to choose
    between.
    """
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
    return [n for n in part.get("names") or [] if n.get("kind") == kind]


def _measured_property(part: Mapping[str, Any]) -> str | None:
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
        # The warning does not say which of the facets varies.
        per_series_axes=("unit", "provenance", "measurementMethod") if per_series else (),
        held_back=_held_back(part, years_asked=years_asked),
    )


def _held_back(part: Mapping[str, Any], *, years_asked: bool) -> tuple[HeldBack, ...]:
    """The runs the served years reach. Beside a closed range of years the part served as asked,
    only the runs within that range.
    """
    coverage = part.get("coverage") or {}
    first, last = coverage.get("from"), coverage.get("to")
    last = last if isinstance(last, int) else None
    # Where the years asked differ from those served, the answer states them in words only, so every
    # run the served years reach stays.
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
        if asked is not None and not (start <= asked[1] and end >= asked[0]):
            continue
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
    return within_read(runs, last_year=last)


def _scope_choices(alternatives: Sequence[Mapping[str, Any]]) -> tuple[ScopeChoiceEntry, ...]:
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


_BETWEEN_SENTENCES = re.compile(r"(?<=[.?!])\s+")


def _near_series(part: Mapping[str, Any]) -> str | None:
    """The heading's sentences that `refusal.detail` does not have. Departures are left out, since
    the digest prints them apart.
    """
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
    # A group the part reads as its members is listed as those members.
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
    """Grouped by the entity's position in the ask, so two ends sharing a text stay two. A position
    with one node in every alternative is an entity the caller pinned, and is left out.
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
    return {
        str(a["dataset"]["id"]): str(a["label"])
        for a in part.get("alternatives") or []
        if (a.get("dataset") or {}).get("id") and a.get("label")
    }


def _warnings(
    warnings: Sequence[Mapping[str, Any]], *, labels: Mapping[str, str] | None = None
) -> tuple[WarningEntry, ...]:
    """A warning names no other spec, save one that a dataset's figures are withheld
    (`WITHHELD_CODES`), which names that dataset by its label in `labels`.
    """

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
