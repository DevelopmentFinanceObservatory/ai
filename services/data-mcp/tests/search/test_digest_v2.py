"""The digest reads the same entries from a `/v2` answer as from the v1 envelope it projects.

`tests/fixtures-v2/` holds one v2 answer per recorded v1 envelope, its `manifest.json` and
its `equality.json`, all written by dfo-apis's `scripts/project_consumer_fixtures.py` for the
`ai` consumer. `equality.json` is dfo-apis's consumer-equality register: one row per v1 member
ai reads, with its v2 home and comparator. `support.consumer_equality` mirrors the
generator's comparators, so each row's counts here equal the manifest's.

For each valid pair, `collect(v1)` and `collect_v2(v2)` are compared entry by entry. Each
entry is read from the register rows `_ENTRY_ROWS` names. Where every entry is equal,
`render` writes the same digest from both. An entry that differs passes only when one of its
rows is not equal on that pair (different, not evidenced, a label beside an equal id that v2
words otherwise, blocked, or served by route 7) or it is a derived line; the pair is then
marked xfail with those rows as the reason. An entry that differs while its rows are equal
fails the test.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Mapping
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from data_mcp.search.digest import DefiniteEntry, NoDataEntry, collect, render
from data_mcp.search.digest_v2 import collect_v2

from ..support import consumer_equality as eq

_ROOT = Path(__file__).resolve().parents[4]
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures-v2"
_MANIFEST = json.loads((_FIXTURES / "manifest.json").read_text())
_ROWS = json.loads((_FIXTURES / "equality.json").read_text())["rows"]
_BY_MEMBER = {row["member"]: row for row in _ROWS}
_VALID = [row for row in _MANIFEST["rows"] if row["status"] == "valid"]

# A line the digest derives from several members. Its inputs have rows of their own; the line
# itself is not compared.
_DERIVED = "derived"

# The register rows each digest entry reads, keyed by the entry's path in `DigestEntries`. The
# longest key that prefixes a differing entry's path names its rows.
_ENTRY_ROWS: Mapping[str, tuple[str, ...]] = {
    ".answered": (_DERIVED,),
    ".skills": ("Resolution.skills", "Skill.description", _DERIVED),
    ".warnings": ("Diagnostics.warnings",),
    ".parts": ("Resolution.parts",),
    ".parts[].variable_text": ("Part.variable_text",),
    ".parts[].sources": ("ParsedSource.polarity",),
    ".parts[].departures": ("Departure.text", "Departure.code"),
    ".parts[].discarded_places": ("Departure.asked",),
    # A refused part shows only the warnings about the refusal; an unresolved ask refuses.
    ".parts[].warnings": ("Warning.code", "Warning.message", "Unresolved.ask"),
    # A v2 warning sits on the part or candidate it concerns, so its spec_id is that dataset's id
    # where v1 leaves None for a warning tied to no one spec.
    ".parts[].warnings[].spec_id": ("Warning.spec_id", _DERIVED),
    ".parts[].body": ("Part.status",),
    ".parts[].body.spec.spec_id": ("Spec.spec_id",),
    ".parts[].body.spec.sentence": ("ResolvedSpec.rendered_sentence",),
    ".parts[].body.spec.confidence": ("ResolvedSpec.confidence",),
    # Served years print for an exact coverage only, which v2 states as `coverage.kind`.
    ".parts[].body.spec.served": ("Coverage.kind", "Coverage.window", _DERIVED),
    ".parts[].body.spec.served_is_asked": ("BaseIdentity.requested_window", "Coverage.kind"),
    ".parts[].body.spec.has_data": ("Coverage.has_data",),
    ".parts[].body.spec.measure.label": ("Shape.label",),
    ".parts[].body.spec.measure.varies_by": ("ResolvedSpec.slots",),
    ".parts[].body.spec.measure.source_codes": ("SourceCode.code",),
    ".parts[].body.spec.measure.source_codes[].source": ("SourceRef.label",),
    ".parts[].body.measure_choice": ("SpecAlternativeMeasure.definition",),
    ".parts[].body.measure_choice.counted_as": ("ResolvedSpec.measure_label", _DERIVED),
    ".parts[].body.measure_choice.alternatives": (
        "SpecAlternativeMeasure.definition",
        "SpecAlternativeMeasure.label",
        "SpecAlternativeMeasure.axis",
    ),
    ".parts[].body.scope_choices": ("ScopeChoice.active", "ScopeChoice.options"),
    ".parts[].body.dropped_scope": ("ScopeChoices.dropped_entries",),
    ".parts[].body.per_series_axes": ("ResolvedFacet.selection",),
    ".parts[].body.facet_options": ("ResolvedSpec.facet_options",),
    ".parts[].body.held_back": ("MissingYear.start_year", "MissingYear.end_year"),
    ".parts[].body.specs": ("CandidateSet.specs",),
    ".parts[].body.matched": ("CandidateSet.specs",),
    ".parts[].body.truncated": ("CandidateSet.truncated",),
    ".parts[].body.message": ("NoData.message",),
    ".parts[].body.unresolved": ("Unresolved.ask",),
    ".parts[].body.reason": ("NoData.reason",),
    ".parts[].body.gate": ("NoData.gate",),
    ".parts[].body.unbound_qualifiers": ("NoData.unbound_qualifiers",),
    ".parts[].body.ambiguous_entities": ("NoData.ambiguous_entities",),
    ".parts[].body.ambiguous_sources": ("NoData.ambiguous_sources",),
    ".parts[].body.checked": ("NoData.elected_count",),
    ".parts[].body.nearest": ("NoData.nearest_real",),
    ".parts[].body.flagged": ("NoData.flagged_match", "Spec.spec_id"),
    ".parts[].body.flagged.entities": ("ResolvedEntity.label", "ResolvedSpec.entities"),
    ".parts[].body.code": ("Unsupported.code",),
    ".parts[].body.detail": ("Unsupported.detail",),
    ".parts[].body.field": ("Unsupported.pointer",),
}


def _at(document: Any, pointer: str) -> Any:
    """The value at an RFC 6901 `pointer` in `document`."""
    for token in pointer.split("/")[1:] if pointer else []:
        key = token.replace("~1", "/").replace("~0", "~")
        document = document[int(key)] if isinstance(document, list) else document[key]
    return document


@cache
def _source(path: str) -> Any:
    return json.loads((_ROOT / path).read_text())


def _pair(row: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    v1 = _at(_source(row["source"]), row["pointer"])
    return v1, json.loads((_FIXTURES / row["v2"]).read_text())


def _differences(v1: object, v2: object, path: str = "") -> Iterator[str]:
    """The paths of the entries that differ between `v1` and `v2`."""
    if type(v1) is not type(v2):
        yield path
    elif dataclasses.is_dataclass(v1) and not isinstance(v1, type):
        for field in dataclasses.fields(v1):
            yield from _differences(
                getattr(v1, field.name), getattr(v2, field.name), f"{path}.{field.name}"
            )
    elif isinstance(v1, tuple) and isinstance(v2, tuple):
        if len(v1) != len(v2):
            yield path
            return
        for a, b in zip(v1, v2, strict=True):
            yield from _differences(a, b, f"{path}[]")
    elif v1 != v2:
        yield path


def _rows_of(path: str) -> tuple[str, ...] | None:
    keys = [key for key in _ENTRY_ROWS if path == key or path.startswith((f"{key}.", f"{key}["))]
    return _ENTRY_ROWS[max(keys, key=len)] if keys else None


def _why(member: str, v1: Mapping[str, Any], v2: Mapping[str, Any]) -> str | None:  # noqa: PLR0911
    """Why `member`'s row lets its entry differ on this pair, or None when the row is equal."""
    if member == _DERIVED:
        return "derived line"
    row = _BY_MEMBER.get(member)
    if row is None:
        return None
    if row["blocked"]:
        return f"{member} ({row['blocked']})"
    if row["v2_path"] == eq.ROUTE_7:
        return f"{member} (route 7)"
    if not row["v2_path"]:
        return f"{member} (home outside the answer)"
    result, text_differs = eq.outcome(row, v1, v2)
    if result != "equal":
        return f"{member} ({result.replace('_', ' ')})"
    return f"{member} (label differs)" if text_differs else None


def _skill_descriptions(v1: Mapping[str, Any]) -> dict[str, str]:
    """The descriptions the skills routes serve, as the v1 envelope repeats them."""
    return {
        skill_id: str(skill.get("description") or "")
        for skill_id, skill in (v1.get("skills") or {}).items()
    }


def test_the_manifest_hashes_the_v1_envelopes_the_tests_hold() -> None:
    stale = [
        row["source"] + row["pointer"]
        for row in _MANIFEST["rows"]
        if "v1_sha256" in row
        and hashlib.sha256(
            json.dumps(
                _at(_source(row["source"]), row["pointer"]),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        != row["v1_sha256"]
    ]
    assert stale == []


def _v1_warnings_only(left: Any, right: Any) -> Any:
    """`right` with each part's warnings cut to the codes the same v1 part states.

    The register compares warning codes as a subset (`Warning.code`): every v1 warning must be
    among the v2 ones, and a warning only v2 states is not a difference.
    """
    if len(left.parts) != len(right.parts):
        return right
    parts = tuple(
        dataclasses.replace(
            b, warnings=tuple(w for w in b.warnings if w.code in {x.code for x in a.warnings})
        )
        for a, b in zip(left.parts, right.parts, strict=True)
    )
    return dataclasses.replace(right, parts=parts)


@pytest.mark.parametrize("row", _VALID, ids=[row["v2"] for row in _VALID])
def test_the_v2_answer_shows_the_entries_of_its_v1_envelope(row: dict[str, Any]) -> None:
    v1, v2 = _pair(row)
    left = collect(v1)
    right = _v1_warnings_only(left, collect_v2(v2, skill_descriptions=_skill_descriptions(v1)))
    reasons: set[str] = set()
    unexplained: list[str] = []
    for path in sorted(set(_differences(left, right))):
        members = _rows_of(path)
        why = [w for m in members or () if (w := _why(m, v1, v2))]
        if why:
            reasons.update(why)
        else:
            unexplained.append(f"{path} reads {members or 'no register row'}")
    assert unexplained == []
    if reasons:
        pytest.xfail("; ".join(sorted(reasons)))
    assert render(right) == render(left)


@cache
def _pairs() -> tuple[tuple[str, dict[str, Any], dict[str, Any]], ...]:
    return tuple((r["v2"], *_pair(r)) for r in _VALID)


def _counts(row: Mapping[str, str]) -> dict[str, Any]:
    """Row `row` counted over every valid pair, as the manifest's `equality` counts it."""
    pairs = _pairs()
    if row["blocked"] or not row["v2_path"]:
        return {"v1_present": sum(eq.v1_holds(row, v1) for _, v1, _ in pairs)}
    if row["v2_path"] == eq.ROUTE_7:
        # dfo-apis builds route 7's pages; a pair whose v1 side holds the member is equal or
        # different there, any other is not evidenced.
        held = sum(eq.v1_holds(row, v1) for _, v1, _ in pairs)
        return {"held": held, "not_evidenced": len(pairs) - held}
    tally: Counter[str] = Counter()
    different: list[str] = []
    for name, v1, v2 in pairs:
        result, text_differs = eq.outcome(row, v1, v2)
        tally[result] += 1
        tally["text_differs"] += text_differs
        if result == "different":
            different.append(name)
    counts: dict[str, Any] = {k: tally[k] for k in ("equal", "different", "not_evidenced")}
    if tally["text_differs"]:
        counts["text_differs"] = tally["text_differs"]
    if different:
        counts["different_pairs"] = sorted(different)
    return counts


@pytest.mark.parametrize("row", _ROWS, ids=[row["member"] for row in _ROWS])
def test_each_register_row_counts_as_the_manifest_counts_it(row: dict[str, str]) -> None:
    expected = _MANIFEST["equality"][row["member"]]
    if row["v2_path"] == eq.ROUTE_7 and not row["blocked"]:
        expected = {
            "held": expected["equal"] + expected["different"],
            "not_evidenced": expected["not_evidenced"],
        }
    assert _counts(row) == expected


def _edit(label: str, *entities: dict[str, Any]) -> dict[str, Any]:
    return {
        "relation": "edit",
        "label": label,
        "ask": {"parts": [{"text": "aid", "entities": list(entities)}]},
    }


def test_an_entity_the_caller_pinned_is_not_listed_as_ambiguous() -> None:
    pinned = {"text": "Congo", "role": "provider", "node": "country/COD"}
    answer = {
        "status": "no_data",
        "parts": [
            {
                "status": "no_data",
                "question": "aid",
                "refusal": {
                    "code": "entity_ambiguous",
                    "alternatives": [
                        _edit(
                            "Guinea",
                            pinned,
                            {"text": "Guinea", "role": "recipient", "node": "country/GIN"},
                        ),
                        _edit(
                            "Guinea-Bissau",
                            pinned,
                            {"text": "Guinea", "role": "recipient", "node": "country/GNB"},
                        ),
                    ],
                },
            }
        ],
    }

    (part,) = collect_v2(answer).parts
    assert isinstance(part.body, NoDataEntry)
    ambiguous = part.body.ambiguous_entities

    assert [(a.text, [c.dcid for c in a.candidates]) for a in ambiguous] == [
        ("Guinea", ["country/GIN", "country/GNB"])
    ]


def test_a_served_span_reads_as_asked_only_when_the_request_gave_a_time() -> None:
    part = {
        "status": "definite",
        "question": "aid",
        "dataset": {"id": "spec_" + "1" * 32},
        "sentence": "Aid.",
        "coverage": {"kind": "exact", "from": 2000, "to": 2023},
    }
    answer = {"status": "definite", "parts": [part]}

    def asked(**kwargs: Any) -> bool:
        (entry,) = collect_v2(answer, **kwargs).parts
        assert isinstance(entry.body, DefiniteEntry)
        return entry.body.spec.served_is_asked

    assert asked() is True
    assert asked(years_asked=[True]) is True
    assert asked(years_asked=[False]) is False
