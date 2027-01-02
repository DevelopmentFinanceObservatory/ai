"""The digest reads the same entries from a `/v2` answer as from the v1 envelope it projects.

`tests/fixtures-v2/` holds one v2 answer per recorded v1 envelope, its `manifest.json` and
its `equality.json`, all written by dfo-apis's `scripts/project_consumer_fixtures.py` for the
`ai` consumer. `tests/fixtures-v2/v1/` holds, under the v2 answer's file name, the v1
envelope it was projected from (the manifest row's `source` at `pointer`), whose hash the
manifest row states as `v1_sha256`. `equality.json` holds dfo-apis's consumer-equality register (`rows`: one row
per v1 member ai reads, with its v2 home and comparator), the row differences dfo-apis's
replay judge approved per file and part (`differences`), and the keys the digest may offer on
one side only (`may_differ`). `support.consumer_equality` mirrors the generator's
comparators, so each row's counts here equal the manifest's.

For each valid pair, the entries v1's digest gathered from the v1 envelope
(`support.v1_digest_entries`) and `collect_v2(v2)` are compared entry by entry, after each side
drops the warnings and departures whose keys `may_differ` licenses on that side
(`test_digest_v2_offered` holds every other key to equality), and the v2 side drops a unit
choice v1 did not offer (`support.consumer_equality.unit_axis_offered`). Each entry is read from the
register rows `_ENTRY_ROWS` names. An entry that differs passes only when one of its rows
explains it on that part:

- `differences` records the row as different on that part, or on the answer;
- the row compares by id, the ids are equal, and only the label beside them differs;
- the register serves the row outside the answer (blocked, route 7, or no v2 path) and the
  v2 entry is empty, since the answer holds nothing there; a false flag is a statement, not
  an empty entry.

An entry `_ENTRY_RELATIONS` names passes, on that part only, when its exact relation holds.

Any other difference fails. Where no entry differs, `render` writes the same digest from both.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from functools import cache
from pathlib import Path
from typing import Any, cast

import pytest
from data_mcp.search.digest import (
    SOURCES_POINTER,
    DefiniteEntry,
    DigestEntries,
    NoDataEntry,
    render,
)
from data_mcp.search.digest_v2 import collect_v2

from ..support import consumer_equality as eq
from ..support.v1_digest_entries import names, v1_entries

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures-v2"
_MANIFEST = json.loads((_FIXTURES / "manifest.json").read_text())
_EQUALITY = json.loads((_FIXTURES / "equality.json").read_text())
_ROWS = _EQUALITY["rows"]
_BY_MEMBER = {row["member"]: row for row in _ROWS}
_VALID = [row for row in _MANIFEST["rows"] if row["status"] == "valid"]

# The register rows each digest entry reads, keyed by the entry's path in `DigestEntries`. The
# longest key that prefixes a differing entry's path names its rows.
_ENTRY_ROWS: Mapping[str, tuple[str, ...]] = {
    ".answered": ("Resolution.parts", "Part.status"),
    ".skills": ("Resolution.skills", "Skill.description"),
    ".warnings": ("Diagnostics.warnings",),
    ".parts": ("Resolution.parts",),
    ".parts[].variable_text": ("Part.variable_text",),
    ".parts[].sources": ("ParsedSource.polarity",),
    ".parts[].departures": ("Departure.text", "Departure.code"),
    ".parts[].discarded_places": ("Departure.asked",),
    # A refused part shows only the warnings about the refusal; an unresolved ask refuses.
    ".parts[].warnings": ("Warning.code", "Warning.message", "Unresolved.ask"),
    ".parts[].warnings[].spec_id": ("Warning.spec_id",),
    ".parts[].body": ("Part.status",),
    ".parts[].body.spec.spec_id": ("Spec.spec_id",),
    ".parts[].body.spec.sentence": ("ResolvedSpec.rendered_sentence",),
    ".parts[].body.spec.confidence": ("ResolvedSpec.confidence",),
    # Served years print for an exact coverage only, which v2 states as `coverage.kind`.
    ".parts[].body.spec.served": ("Coverage.kind", "Coverage.window"),
    ".parts[].body.spec.served_is_asked": ("BaseIdentity.requested_window", "Coverage.kind"),
    ".parts[].body.spec.has_data": ("Coverage.has_data",),
    ".parts[].body.spec.measure.label": ("Shape.label",),
    ".parts[].body.spec.measure.varies_by": ("ResolvedSpec.slots",),
    ".parts[].body.spec.measure.source_codes": ("SourceCode.code",),
    ".parts[].body.spec.measure.source_codes[].source": ("SourceRef.label",),
    ".parts[].body.measure_choice": ("SpecAlternativeMeasure.definition",),
    ".parts[].body.measure_choice.counted_as": ("ResolvedSpec.measure_label",),
    ".parts[].body.measure_choice.alternatives": (
        "SpecAlternativeMeasure.definition",
        "SpecAlternativeMeasure.label",
        "SpecAlternativeMeasure.axis",
    ),
    ".parts[].body.scope_choices": ("ScopeChoice.active", "ScopeChoice.options"),
    ".parts[].body.per_series_axes": ("ResolvedFacet.selection",),
    ".parts[].body.held_back": ("MissingYear.start_year", "MissingYear.end_year"),
    ".parts[].body.specs": ("CandidateSet.specs",),
    ".parts[].body.matched": ("CandidateSet.specs",),
    ".parts[].body.truncated": ("CandidateSet.truncated",),
    ".parts[].body.message": ("NoData.message",),
    ".parts[].body.unresolved": ("Unresolved.ask",),
    ".parts[].body.reason": ("NoData.reason",),
    ".parts[].body.unbound_qualifiers": ("NoData.unbound_qualifiers",),
    ".parts[].body.ambiguous_entities": ("NoData.ambiguous_entities",),
    ".parts[].body.checked": ("NoData.elected_count",),
    ".parts[].body.nearest": ("NoData.nearest_real",),
    ".parts[].body.flagged": ("NoData.flagged_match", "Spec.spec_id"),
    ".parts[].body.near_series": ("NoData.flagged_match",),
    ".parts[].body.flagged.entities": ("ResolvedEntity.label", "ResolvedSpec.entities"),
    ".parts[].body.code": ("Unsupported.code",),
    ".parts[].body.detail": ("Unsupported.detail",),
    ".parts[].body.field": ("Unsupported.pointer",),
}


# Entries v2 states as a flag, warning, departure or year span where v1 states another
# value or none: the keys `may_differ` licenses for that statement on the v2 side explain the
# entry's difference. `{years}` stands for the v2 spec's served years, `from-to`.
_ENTRY_KEYS: Mapping[str, tuple[str, ...]] = {
    ".parts[].body.spec.confidence": ("warning:loose_match",),
    ".parts[].body.spec.served": ("served:{years}",),
    ".parts[].body.spec.served_is_asked": ("asked:{years}",),
}

# Entries an exact relation explains on one part of one pair, where v2's statement is the
# truer one (`support.consumer_equality`'s digest relations).
_ENTRY_RELATIONS: Mapping[str, Callable[[Mapping[str, Any], Mapping[str, Any], int], bool]] = {
    ".parts[].body.spec.confidence": eq.merged_spec_unrated,
    ".parts[].body.spec.served_is_asked": eq.clamped_window_served,
    ".parts[].body.scope_choices[].others": eq.unavailable_scope_options_withheld,
    ".parts[].body.flagged": eq.unelected_reading_in_words,
    ".parts[].body.near_series": eq.unelected_reading_in_words,
}

# The members that hold an entry's words, and those that hold the id beside them. Words
# beside an equal id are a label, and a label is not compared where an id exists.
_WORDS = frozenset({"label", "text", "description", "sentence", "counted_as"})
_IDS = ("ref", "spec_id", "dcid", "skill_id", "measured_property")


@cache
def _v1(name: str) -> Any:
    """The v1 envelope the v2 answer `name` was projected from."""
    return json.loads((_FIXTURES / "v1" / name).read_text())


def _pair(row: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    return _v1(row["v2"]), json.loads((_FIXTURES / row["v2"]).read_text())


def _differences(v1: object, v2: object, path: str = "") -> Iterator[str]:
    """The paths of the entries that differ between `v1` and `v2`, each list index stated
    (`.parts[0].warnings[1].code`)."""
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
        for index, (a, b) in enumerate(zip(v1, v2, strict=True)):
            yield from _differences(a, b, f"{path}[{index}]")
    elif v1 != v2:
        yield path


_INDEX = re.compile(r"\[\d+\]")
_PART = re.compile(r"^\.parts\[(\d+)\]")


def _rows_of(path: str) -> tuple[str, ...]:
    """The register rows the entry at `path` reads: those of the longest `_ENTRY_ROWS` key
    that prefixes it, list indexes read as `[]`."""
    path = _INDEX.sub("[]", path)
    keys = [key for key in _ENTRY_ROWS if path == key or path.startswith((f"{key}.", f"{key}["))]
    return _ENTRY_ROWS[max(keys, key=len)] if keys else ()


def _part_of(path: str) -> int | None:
    """The index of the part the entry at `path` sits in; None for an answer-level entry."""
    found = _PART.match(path)
    return int(found[1]) if found else None


def _entry_at(entries: object, path: str) -> object:
    """The entry at `path` in `entries`."""
    for name, index in re.findall(r"\.(\w+)|\[(\d+)\]", path):
        entries = (
            getattr(entries, name) if name else cast("tuple[object, ...]", entries)[int(index)]
        )
    return entries


def _label_beside_equal_id(left: DigestEntries, right: DigestEntries, path: str) -> bool:
    """Whether the entry at `path` is words whose entry on both sides holds the same id."""
    parent, _, member = path.rpartition(".")
    if member not in _WORDS:
        return False
    a, b = _entry_at(left, parent), _entry_at(right, parent)
    return any(
        (found := getattr(a, name, None)) and found == getattr(b, name, None) for name in _IDS
    )


def _licensed_statement(path: str, file: str, right: DigestEntries) -> bool:
    """Whether `may_differ` licenses, on the v2 side of the entry's part, a key that states
    the entry at `path` as a flag, warning, departure or year span (`_ENTRY_KEYS`); `right`
    is the v2 side's entries, whose spec gives the served years."""
    served = getattr(_entry_at(right, path.rpartition(".")[0]), "served", None)
    years = f"{served[0]}-{served[1]}" if served else ""
    keys = [k.format(years=years) for k in _ENTRY_KEYS.get(_INDEX.sub("[]", path), ())]
    part = _part_of(path)
    licensed = _licensed(file, "v2_only")
    return part is not None and part < len(licensed) and bool(licensed[part] & set(keys))


def _recorded(file: str) -> set[tuple[str, int | None]]:
    """The register rows `differences` records as different on `file`, with their part."""
    return {(item["name"], item["part"]) for item in _EQUALITY["differences"].get(file, [])}


def _explains(
    member: str,
    v1: Mapping[str, Any],
    v2: Mapping[str, Any],
    *,
    part: int | None,
    recorded: set[tuple[str, int | None]],
    v2_empty: bool,
) -> bool:
    """Whether `member`'s row explains a difference of its entry in `part` on this pair."""
    row = _BY_MEMBER.get(member)
    if row is None:
        return False
    if (member, part) in recorded or (member, None) in recorded:
        return True
    if row["blocked"] or row["v2_path"] in ("", eq.ROUTE_7):
        return v2_empty
    return row["comparator"] == "id" and eq.outcome(row, v1, v2) == ("equal", True)


def _without_licensed(entries: DigestEntries, licences: list[set[str]]) -> DigestEntries:
    """`entries` without the warnings and departures whose keys `licences` (per part, the
    keys `may_differ` licenses on this side) holds."""
    parts = tuple(
        dataclasses.replace(
            part,
            warnings=tuple(
                w
                for w in part.warnings
                if f"warning:{w.code}" not in licensed | eq.GROUP_MEMBER_WARNINGS
            ),
            departures=tuple(d for d in part.departures if f"departure:{d.code}" not in licensed),
        )
        for index, part in enumerate(entries.parts)
        for licensed in [licences[index] if index < len(licences) else set()]
    )
    return dataclasses.replace(entries, parts=parts)


def _without_unit_axis(
    entries: DigestEntries, v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> DigestEntries:
    """`entries`, read from `v2`, without the unit choice of each definite part on which v2
    alone offers one (`support.consumer_equality.unit_axis_offered`)."""
    parts = []
    for index, part in enumerate(entries.parts):
        body = part.body
        unit = eq.unit_axis_offered(v1, v2, index)
        if unit is None or not isinstance(body, DefiniteEntry):
            parts.append(part)
            continue
        kept = tuple(c for c in body.scope_choices if (c.axis, c.active_label) != ("unit", unit))
        parts.append(dataclasses.replace(part, body=dataclasses.replace(body, scope_choices=kept)))
    return dataclasses.replace(entries, parts=tuple(parts))


def _licensed(file: str, side: str) -> list[set[str]]:
    """Per part, the digest keys `may_differ` licenses on `side` of `file`."""
    return [
        set((part.get("digest") or {}).get(side) or {})
        for part in _EQUALITY["may_differ"].get(file, [])
    ]


def test_the_manifest_hashes_the_v1_envelopes_the_tests_hold() -> None:
    assert sorted(row["v2"] for row in _VALID) == sorted(
        path.name for path in (_FIXTURES / "v1").glob("*.json")
    )
    stale = [
        row["v2"]
        for row in _VALID
        if hashlib.sha256(
            json.dumps(
                _v1(row["v2"]),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        != row["v1_sha256"]
    ]
    assert stale == []


def unexplained(row: Mapping[str, Any]) -> tuple[list[str], DigestEntries, DigestEntries]:
    """The entries that differ on `row`'s pair with no row to explain them, and the two
    sides' entries the comparison read."""
    v1, v2 = _pair(row)
    file = row["v2"]
    left = _without_licensed(v1_entries(file), _licensed(file, "v1_only"))
    right = _without_licensed(
        _without_unit_axis(
            collect_v2(v2, years_asked=eq.years_asked(v1)),
            v1,
            v2,
        ),
        _licensed(file, "v2_only"),
    )
    recorded = _recorded(file)
    out = []
    for path in sorted(set(_differences(left, right))):
        if _label_beside_equal_id(left, right, path) or _licensed_statement(path, file, right):
            continue
        relation = _ENTRY_RELATIONS.get(_INDEX.sub("[]", path))
        part = _part_of(path)
        if relation is not None and part is not None and relation(v1, v2, part):
            continue
        members = _rows_of(path)
        # A flag states a value: only an absent or empty entry is the answer holding nothing.
        found = _entry_at(right, path)
        empty = found is None or (not isinstance(found, bool) and found in ((), "", 0))
        if not any(
            _explains(m, v1, v2, part=_part_of(path), recorded=recorded, v2_empty=empty)
            for m in members
        ):
            out.append(f"{path} reads {members or 'no register row'}")
    return out, left, right


@pytest.mark.parametrize("row", _VALID, ids=[row["v2"] for row in _VALID])
def test_the_v2_answer_shows_the_entries_of_its_v1_envelope(row: dict[str, Any]) -> None:
    missing, left, right = unexplained(row)

    assert missing == []
    if not any(_differences(left, right)):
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
        # dfo-apis judges a route 7 row on the pages its replay reads; a projected pair calls
        # no route 7, so every pair is not evidenced.
        return {"equal": 0, "different": 0, "not_evidenced": len(pairs)}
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
    assert _counts(row) == _MANIFEST["equality"][row["member"]]


def test_the_v1_envelopes_keep_the_inputs_to_the_options_replay() -> None:
    """Count the source values independently of evidence from the options route."""
    assert {
        row["member"]: sum(eq.v1_holds(row, v1) for _, v1, _ in _pairs())
        for row in _ROWS
        if row["v2_path"] == eq.ROUTE_7 and not row["blocked"]
    } == {
        "ConversionCurrency.base_year_max": 170,
        "ConversionCurrency.base_year_min": 170,
        "ConversionCurrency.code": 170,
        "ConversionCurrency.constant_years": 170,
        "ConversionCurrency.current_years": 170,
        "ConversionCurrency.noun": 170,
        "EntityOptions.options": 0,
        "EntityOptions.role": 84,
        "EntityOptions.truncated": 84,
        "FacetOptions.axis": 217,
        "FacetOptions.options": 217,
        "FacetOptions.truncated": 217,
        "ResolvedSpec.facet_options": 217,
        "ResolvedSpec.unit_conversion": 170,
        "SlotOption.coverage": 0,
        "SlotOption.value": 216,
        "UnitConversion.currencies": 170,
        "UnitConversion.default_base_year": 170,
        "UnitConversion.role_currencies": 121,
    }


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


def test_the_digest_reads_references_from_names_and_not_from_the_sentence() -> None:
    part = {
        "status": "definite",
        "question": "aid",
        "dataset": {"id": "spec_" + "1" * 32},
        "sentence": "Aid.",
        "tokens": [
            {"kind": "measure", "text": "the sentence's words", "segment": "heading"},
            {"kind": "code", "text": "SENTENCE", "segment": "byline"},
            {"kind": "recipient", "text": "Sentence", "node": "country/KEN", "segment": "heading"},
        ],
        "names": [
            {
                "kind": "measure",
                "label": "Gross disbursements",
                "node": "amount",
                "origin": "asked",
            },
            {"kind": "code", "text": "DT.DOD", "exact": True},
            {"kind": "source", "label": "CRS", "node": "provenance/CRS", "origin": "asked"},
            {"kind": "source", "label": "IDS", "node": "provenance/IDS", "origin": "excluded"},
            {"kind": "source", "label": "DAC2a", "node": "provenance/DAC2a", "origin": "served"},
        ],
        "alternatives": [
            {
                "relation": "measure",
                "dataset": {"id": "spec_" + "2" * 32},
                "label": "net disbursements",
                "axis": "what",
            }
        ],
    }

    (entry,) = collect_v2({"status": "definite", "parts": [part]}).parts
    assert isinstance(entry.body, DefiniteEntry)

    assert entry.body.spec.measure.label == "Gross disbursements"
    assert [c.code for c in entry.body.spec.measure.source_codes] == ["DT.DOD"]
    assert entry.body.measure_choice is not None
    assert entry.body.measure_choice.measured_property == "amount"
    assert [(s.text, s.ref, s.excluded) for s in entry.sources] == [
        ("CRS", "provenance/CRS", False),
        ("IDS", "provenance/IDS", True),
    ]


@pytest.mark.parametrize("code", ["observations_withdrawn", "withdrawal_check_failed"])
@pytest.mark.parametrize("status", ["definite", "candidates", "no_data"])
def test_withheld_figures_are_stated_once_beside_their_dataset_and_never_as_high_confidence(
    code: str, status: str
) -> None:
    gone, kept = "spec_" + "1" * 32, "spec_" + "2" * 32
    warning = {"code": code, "detail": "No figures shown.", "dataset": {"id": gone}}
    parts: dict[str, dict[str, Any]] = {
        "definite": {"dataset": {"id": gone}, "sentence": "Aid."},
        "candidates": {
            "candidates": [
                {"dataset": {"id": gone}, "sentence": "Aid.", "warnings": [warning]},
                {"dataset": {"id": kept}, "sentence": "Debt."},
            ],
            "candidates_total": 2,
        },
        "no_data": {
            "refusal": {"code": "no_observations", "detail": "None."},
            "alternatives": [
                {"relation": "nearest", "dataset": {"id": gone}, "sentence": "Aid."},
                {"relation": "nearest", "dataset": {"id": kept}, "sentence": "Debt."},
            ],
        },
    }
    part = {"status": status, "question": "aid", "warnings": [warning], **parts[status]}

    text = render(collect_v2({"status": status, "parts": [part]}))

    assert text.count("No figures shown.") == 1
    own, _, other = text.partition(kept)
    assert "No figures shown." in own
    assert "Confidence high" not in own
    assert ("Confidence high" in other) == (status == "candidates")


def test_series_with_their_own_facets_are_said_to_vary_by_unit_source_or_method() -> None:
    part = {
        "status": "definite",
        "question": "aid",
        "dataset": {"id": "spec_" + "1" * 32},
        "sentence": "Aid.",
        "warnings": [
            {"code": "unit_per_series", "params": {"members": [{"id": "sv", "label": "Aid"}]}}
        ],
    }

    text = render(collect_v2({"status": "definite", "parts": [part]}))

    assert "Unit, source or method varies by series." in text


@pytest.mark.parametrize("code", ["members_left_out", "group_total_differs"])
def test_a_warning_about_the_members_of_a_group_is_said(code: str) -> None:
    part = {
        "status": "definite",
        "question": "aid",
        "dataset": {"id": "spec_" + "1" * 32},
        "sentence": "Aid.",
        "warnings": [{"code": code, "severity": "warn", "detail": "Two members are missing."}],
    }

    text = render(collect_v2({"status": "definite", "parts": [part]}))

    assert "Two members are missing." in text


@pytest.mark.parametrize(
    ("alternative", "named"),
    [({"label": "Net aid"}, "Net aid"), ({}, "spec_gone")],
    ids=["label", "id"],
)
def test_a_withheld_dataset_the_part_does_not_offer_is_named(
    alternative: dict[str, Any], named: str
) -> None:
    dataset = {"id": "spec_gone"}
    part = {
        "status": "no_data",
        "refusal": {"code": "no_observations", "detail": "None."},
        "alternatives": [{"relation": "related", "dataset": dataset, **alternative}],
        "warnings": [
            {"code": "observations_withdrawn", "detail": "No figures shown.", "dataset": dataset}
        ],
    }

    text = render(collect_v2({"status": "no_data", "parts": [part]}))

    assert f"[{named}] No figures shown." in text


def test_a_flagged_match_lists_recipients_before_providers_as_v1_does() -> None:
    part = {
        "status": "no_data",
        "question": "aid",
        "dataset": {"id": "spec_" + "1" * 32},
        "sentence": "Aid from France to Guatemala.",
        "refusal": {"code": "qualifier_not_bound"},
        "names": [
            {"kind": "provider", "label": "France", "node": "country/FRA", "origin": "asked"},
            {"kind": "recipient", "label": "Guatemala", "node": "country/GTM", "origin": "asked"},
            {"kind": "provider", "label": "Spain", "node": "country/ESP", "origin": "asked"},
        ],
    }

    (entry,) = collect_v2({"status": "no_data", "parts": [part]}).parts
    assert isinstance(entry.body, NoDataEntry)
    assert entry.body.flagged is not None

    assert [(e.label, e.side) for e in entry.body.flagged.entities] == [
        ("Guatemala", "destination"),
        ("France", "origin"),
        ("Spain", "origin"),
    ]


_REFUSED = 'No series for "aid per person" is in the form it asks for.'


def _refused(heading: str, detail: str, **members: Any) -> str:
    """The digest of a refused part with `heading`, a departure after it, and `detail`."""
    limit = " This check covered only gross."
    part = {
        "status": "no_data",
        "question": "aid per person",
        "names": [],
        "sentence": f"{heading}{limit}",
        "tokens": [
            {"kind": "text", "segment": "heading", "text": heading},
            {"kind": "text", "segment": "departure", "text": limit},
        ],
        "refusal": {"code": "no_observations", "detail": detail},
        **members,
    }
    return render(collect_v2({"status": "no_data", "parts": [part]}))


@pytest.mark.parametrize(
    ("before", "after", "near"),
    [
        ("", " No other dataset serves this.", "The closest series is Kenya's GDP."),
        ("", "", "Data exists for Kenya's GDP. Check that it measures what you asked for."),
        ("DFO elected 1 reading. ", " No other dataset serves this.", ""),
        ("DFO elected 1 reading. ", "", "The closest series is the U.S. GDP."),
    ],
)
def test_a_refusal_shows_the_series_its_sentence_names_and_claims_no_more_than_search(
    before: str, after: str, near: str
) -> None:
    detail = f"{before}{_REFUSED}{after}"

    text = _refused(f"{_REFUSED} {near}".strip(), detail)

    shown = [detail, near, SOURCES_POINTER]
    assert text.split("\n\n") == [section for section in shown if section]


@pytest.mark.parametrize(
    ("code", "checked", "warned", "line"),
    [
        ("no_observations", 1, [], "Checked 1 matching indicator. It has no data for this ask."),
        (
            "no_observations",
            1_500,
            [],
            "Checked 1,500 matching indicators. None has data for this ask.",
        ),
        (
            "qualifier_not_bound",
            1,
            [],
            "Checked 1 matching indicator. It does not match every term asked for.",
        ),
        (
            "qualifier_not_bound",
            6_310,
            [],
            "Checked 6,310 matching indicators. None matches every term asked for.",
        ),
        ("no_observations", 3, ["un_system_unavailable"], None),
        ("no_observations", 3, ["withheld_by_registry"], None),
        ("timed_out", 3, [], None),
        ("a_code_not_in_the_contract", 3, [], None),
    ],
)
def test_the_count_of_indicators_checked_says_no_more_than_was_read(
    code: str, checked: int, warned: list[str], line: str | None
) -> None:
    refusal = {"code": code, "detail": _REFUSED, "params": {"elected_count": checked}}

    text = _refused(
        _REFUSED, _REFUSED, refusal=refusal, warnings=[{"code": w, "detail": w} for w in warned]
    )

    assert [s for s in text.split("\n\n") if s.startswith("Checked")] == ([line] if line else [])


@pytest.mark.parametrize(
    ("code", "warned", "header"),
    [
        ("no_observations", [], "Search resolved this ask but found no data."),
        ("timed_out", [], "Search ran out of time before it could answer this ask."),
        ("a_code_not_in_the_contract", [], "Search could not answer this ask."),
        (
            "no_observations",
            ["un_system_unavailable"],
            "Search resolved this ask but could not read all its data.",
        ),
        (
            "no_observations",
            ["withheld_by_registry"],
            "Search resolved this ask but its figures are withheld.",
        ),
    ],
)
def test_a_part_with_no_message_says_no_data_only_where_search_read_it_all(
    code: str, warned: list[str], header: str
) -> None:
    text = _refused(
        "", "", refusal={"code": code}, warnings=[{"code": w, "detail": w} for w in warned]
    )

    assert text.startswith(header)


@pytest.mark.parametrize(
    ("code", "warned", "header"),
    [
        ("timed_out", [], "Search ran out of time before it could answer this ask."),
        (
            "no_observations",
            ["un_system_unavailable"],
            "Search resolved this ask but could not read all its data.",
        ),
        (
            "no_observations",
            ["withheld_by_registry"],
            "Search resolved this ask but its figures are withheld.",
        ),
    ],
)
def test_a_part_not_read_in_full_leaves_out_search_s_own_message(
    code: str, warned: list[str], header: str
) -> None:
    text = _refused(
        "No series has data at Kenya.",
        "DFO elected 3 readings and none has data at Kenya.",
        refusal={"code": code, "detail": "DFO elected 3 readings and none has data at Kenya."},
        warnings=[{"code": w, "detail": "Left out."} for w in warned],
    )

    assert text.startswith(header)
    assert "has data at Kenya" not in text


_OTHER_ID = "spec_" + "1" * 32


@pytest.mark.parametrize(
    ("said", "shown"),
    [
        (
            " Data exists for Kenya's GDP.",
            f'Nearby, for another measure: "Kenya\'s GDP."  [{_OTHER_ID}]',
        ),
        # dfo-apis leaves an alternate with the question's sides swapped out of the heading.
        ("", SOURCES_POINTER),
    ],
)
def test_a_reading_of_another_measure_is_offered_as_one_where_the_heading_names_it(
    said: str, shown: str
) -> None:
    other = {
        "relation": "alternate",
        "label": "Kenya's GDP",
        "sentence": "Kenya's GDP.",
        "dataset": {"id": _OTHER_ID},
    }

    text = _refused(f"{_REFUSED}{said}", _REFUSED, alternatives=[other])

    assert text.split("\n\n") == [_REFUSED, shown]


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


_MERGED = "share_of--share-g7-africa-of-g7-developing-inclusive--recording.searches_1_envelope.json"
_CLAMPED = (
    "share_of--share-g7-africa-of-g7-developing-inclusive--answers--2a143b02a29bae5a"
    ".answer_meta_org_one_dfo_1search_envelope.json"
)


def _named_pair(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A deep copy of the valid pair whose v2 file is `name`."""
    (row,) = [row for row in _VALID if row["v2"] == name]
    return cast("tuple[dict[str, Any], dict[str, Any]]", copy.deepcopy(_pair(row)))


def _unmerge(v1: dict[str, Any], v2: dict[str, Any]) -> None:
    v1["parts"][0]["spec"]["spec_id"] = "spec_" + "0" * 32


def _loose(v1: dict[str, Any], v2: dict[str, Any]) -> None:
    v2["parts"][0]["warnings"] = [{"code": "loose_match", "detail": "A loose match."}]


@pytest.mark.parametrize(
    ("edit", "related"),
    [(None, True), (_unmerge, False), (_loose, False)],
    ids=["merged", "unmerged", "v2_loose_match"],
)
def test_an_unrated_merged_spec_relates_to_a_v2_part_without_loose_match(
    edit: Callable[[dict[str, Any], dict[str, Any]], None] | None, related: bool
) -> None:
    v1, v2 = _named_pair(_MERGED)
    if edit is not None:
        edit(v1, v2)

    assert eq.merged_spec_unrated(v1, v2, 0) is related


def _no_departure(v1: dict[str, Any], v2: dict[str, Any]) -> None:
    v2["parts"][0]["departures"] = []


def _other_years(v1: dict[str, Any], v2: dict[str, Any]) -> None:
    v2["parts"][0]["coverage"]["from"] += 1


@pytest.mark.parametrize(
    ("edit", "related"),
    [(None, True), (_no_departure, False), (_other_years, False)],
    ids=["clamped", "no_departure", "years_differ"],
)
def test_a_clamped_asked_window_relates_to_v2_served_years_beside_its_departure(
    edit: Callable[[dict[str, Any], dict[str, Any]], None] | None, related: bool
) -> None:
    v1, v2 = _named_pair(_CLAMPED)
    if edit is not None:
        edit(v1, v2)

    assert eq.clamped_window_served(v1, v2, 0) is related
    assert eq.related_keys(v1, v2, 0) == (
        ({"asked:1975-2024"}, {"served:1975-2024"}) if related else (set(), set())
    )


def _v1_unit_sibling(v1: dict[str, Any], v2: dict[str, Any]) -> None:
    v1["parts"][0]["spec"]["resolved"]["alternative_measures"] = [
        {"axis": "unit", "label": "constant prices"}
    ]


def _no_active_unit(v1: dict[str, Any], v2: dict[str, Any]) -> None:
    for alternative in v2["parts"][0]["alternatives"]:
        if alternative.get("axis") == "unit":
            alternative["active"] = False


@pytest.mark.parametrize(
    ("edit", "related"),
    [(None, "Current US dollars"), (_v1_unit_sibling, None), (_no_active_unit, None)],
    ids=["v2_only", "v1_price_sibling", "no_active_unit"],
)
def test_a_unit_choice_relates_only_where_v1_offered_no_other_prices(
    edit: Callable[[dict[str, Any], dict[str, Any]], None] | None, related: str | None
) -> None:
    v1, v2 = _named_pair(_MERGED)
    if edit is not None:
        edit(v1, v2)

    assert eq.unit_axis_offered(v1, v2, 0) == related


def test_the_recorded_v1_entries_cover_every_valid_pair() -> None:
    assert names() == {row["v2"] for row in _VALID}
