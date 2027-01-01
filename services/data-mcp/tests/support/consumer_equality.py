"""Judge whether a v1 search answer and its v2 projection show a consumer the same entries.

A mirror of dfo-apis's `scripts/consumer_equality.py`, which the fixture generator runs to
count each row in `tests/fixtures-v2/manifest.json`. The rows come from
`tests/fixtures-v2/equality.json`. `outcome` applies one row to one pair of a v1 envelope and
a v2 answer. `digest_keys` reads, per part, what the digest offers from its own entries, keyed
as `equality.json`'s `may_differ` keys are.

A consumer's mirror implements:

- the path walker: `[]` and `{}` walk a list or a map, `[k=v,...]` keeps the items whose
  members equal those values, `[k!=v]` keeps the items whose member is not `v` (an absent
  member reads as empty, so `[k!=]` keeps the items that have `k`), and `a | b` reads both;
- `id`: an object's id is its first string member among `_ID_KEYS` (`ref`, `node`, `id`,
  `spec_id`, `dcid`, `key`, `measured_property`), followed into a nested object; a label
  or text leaf stands for its object's id, or its `entity_refs`;
- `value` as a subset: every v1 value is among the v2 values, and a false flag equals an
  absent member;
- `map`: each v1 value needs a key in the row's `map` and one of that key's v2 values at
  the v2 path, `-` meaning nothing there;
- `keyed`: each leaf is keyed by a member of the object that holds it, the row's `map`
  naming that member on each side as `v1 member=v2 member`; every v1 key needs a v2 object
  with the same key and an equal value, a false flag equalling an absent member;
- `sequence` exact up to the contract's caps, and `text` exact or equal when joined;
- rows whose `blocked` is `step 4 route 6`, `v1 route` or `derived` are counted, never
  compared; a `derived` row names the test that holds its cases.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

from data_mcp.search.digest import (
    CandidatesEntry,
    DefiniteEntry,
    DigestEntries,
    NoDataEntry,
    UnsupportedEntry,
)

ROUTE_7 = "route 7"
"""The `v2_path` of a row compared against route 7's option pages."""

Outcome = Literal["equal", "different", "not_evidenced"]

CAPS = {"measure": 3, "related": 5, "nearest": 3, "alternate": 1, "scope": 6, "candidates": 10}
"""The contract's caps: alternatives per relation (scope per axis) and candidates per part."""

_ID_KEYS = ("ref", "node", "id", "spec_id", "dcid", "key", "measured_property")

GROUP_MEMBER_WARNINGS = frozenset({"warning:members_left_out", "warning:group_total_differs"})
"""Digest keys v2 alone has: v1's digest said nothing of the members a group's figures lack."""

_SEGMENT = re.compile(r"^(?P<name>[A-Za-z_]*)(?:(?P<all>\[\]|\{\})|\[(?P<where>[^\]]+)\])?$")


# ---------------------------------------------------------------- reading paths


def _parse(segment: str) -> tuple[str, str | None, dict[str, str]]:
    match = _SEGMENT.match(segment)
    if match is None:
        raise ValueError(f"not a path segment: {segment!r}")
    where = dict(w.split("=", 1) for w in (match["where"] or "").split(",") if w)
    return match["name"], match["all"] or ("[]" if where else None), where


def _keeps(item: Any, where: Mapping[str, str]) -> bool:
    """Whether `item` holds every `k=v` of `where`; a key ending `!` (`k!=v`) keeps the items
    whose member is not `v`, an absent member reading as empty."""
    if not isinstance(item, Mapping):
        return False
    for key, value in where.items():
        if key.endswith("!"):
            found = item.get(key[:-1])
            if (found or "") == value or json.dumps(found) == value:
                return False
        elif not (json.dumps(item.get(key)) == value or item.get(key) == value):
            return False
    return True


def walk(value: Any, path: str) -> Iterator[tuple[Any, str, Any]]:
    """Every leaf `path` reaches under `value`, as (parent object, key, value). A leaf that
    is a list yields once, as the list."""
    segments = path.split(".") if path else []
    yield from _walk(value, segments, None, "")


def _walk(value: Any, segments: Sequence[str], parent: Any, key: str) -> Iterator[Any]:
    if value is None:
        return
    if not segments:
        yield parent, key, value
        return
    name, many, where = _parse(segments[0])
    rest = segments[1:]
    child = value.get(name) if name and isinstance(value, Mapping) else (None if name else value)
    if many is None:
        yield from _walk(child, rest, value, name)
        return
    # A filter over one object keeps or drops the object itself.
    if where and isinstance(child, Mapping):
        child = [child]
    items = child.values() if many == "{}" and isinstance(child, Mapping) else child
    if not isinstance(items, list | tuple) and not (many == "{}" and isinstance(child, Mapping)):
        return
    for item in items:
        if not where or _keeps(item, where):
            yield from _walk(item, rest, value, name)


def envelope_paths(row: Mapping[str, str]) -> list[str]:
    """The row's v1 paths that read the envelope; a stream event's path (`event:...`) reads
    no envelope."""
    return [p for p in row["v1_paths"].split() if all(_SEGMENT.match(s) for s in p.split("."))]


def _split_parts(path: str) -> str | None:
    """`path` under one part, or None when it does not start at `parts[]`."""
    return path.removeprefix("parts[].") if path.startswith("parts[].") else None


# ---------------------------------------------------------------- comparing


def _canon(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def _id_of(value: Any) -> str | None:
    if isinstance(value, Mapping):
        for key in _ID_KEYS:
            found = value.get(key)
            if isinstance(found, str):
                return found
            if isinstance(found, Mapping):
                return _id_of(found)
        return None
    return value if isinstance(value, str) else None


def _v1_ids(leaves: Sequence[tuple[Any, str, Any]]) -> tuple[list[str], list[str]]:
    """The ids the v1 leaves name, and their labels: a label or text leaf names the id of its
    object (`ref`, `entity_refs`), any other leaf its own id."""
    ids: list[str] = []
    labels: list[str] = []
    for parent, key, value in leaves:
        if key in ("label", "text") and isinstance(parent, Mapping):
            labels.append(_canon(value))
            refs = parent.get("entity_refs")
            if isinstance(refs, list):
                ids += [r for r in refs if isinstance(r, str)]
            elif (found := _id_of(parent)) is not None:
                ids.append(found)
            continue
        for item in value if isinstance(value, list) else [value]:
            if (found := _id_of(item)) is not None:
                ids.append(found)
    return ids, labels


def _text_of(value: Any) -> str | None:
    if isinstance(value, Mapping):
        text = value.get("text")
        found = text if isinstance(text, str) else value.get("label")
        return found if isinstance(found, str) else None
    return value if isinstance(value, str) else None


def _flat(leaves: Sequence[tuple[Any, str, Any]]) -> list[Any]:
    out: list[Any] = []
    for _, _, value in leaves:
        out += (
            value
            if isinstance(value, list) and value and not isinstance(value[0], int)
            else [value]
        )
    return out


def _cap(v2_path: str) -> int | None:
    for relation in ("measure", "related", "nearest", "alternate", "scope"):
        if f"relation={relation}" in v2_path:
            return CAPS[relation]
    return CAPS["candidates"] if "candidates[]" in v2_path else None


def parse_map(text: str) -> dict[str, frozenset[str]]:
    """A row's `map` column: each v1 value and the v2 values it may become, `-` for no value
    at the v2 path. `a=x/y b=-` reads as {"a": {"x", "y"}, "b": {"-"}}."""
    out: dict[str, frozenset[str]] = {}
    for pair in text.split():
        key, _, values = pair.partition("=")
        if not key or not values:
            raise ValueError(f"not a map pair: {pair!r}")
        out[key] = frozenset(values.split("/"))
    return out


def _map_key(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return _canon(value)


def _mapped(table: Mapping[str, frozenset[str]], v1_values: Sequence[Any], v2: set[str]) -> bool:
    """Whether every v1 value has a key and one of its v2 values (or, for `-`, nothing) is at
    the v2 path."""
    for value in v1_values:
        allowed = table.get(_map_key(value))
        if allowed is None or not (allowed & v2 or ("-" in allowed and not v2)):
            return False
    return True


def _compare(  # noqa: PLR0911 - one return per comparator outcome, as the source reads
    comparator: str,
    v1_paths: Sequence[str],
    v2_paths: Sequence[str],
    v1: Any,
    v2: Any,
    table: Mapping[str, frozenset[str]] | None = None,
) -> tuple[Outcome, bool]:
    """The outcome of one row within one scope (a part or the whole answer), and whether the
    labels beside equal ids differ. `table` is the row's map, for the `map` comparator."""
    if comparator == "keyed":
        return _keyed(table or {}, v1_paths, v2_paths, v1, v2), False
    v1_leaves = [leaf for p in v1_paths for leaf in walk(v1, p)]
    v2_leaves = [leaf for p in v2_paths for leaf in walk(v2, p)]
    v1_values = [v for v in _flat(v1_leaves) if v not in (None, "", [], {})]
    v2_values = [v for v in _flat(v2_leaves) if v not in (None, "", [], {})]
    if comparator == "map":
        if not v1_values:
            # A `-` key maps an absent v1 member to nothing at the v2 path.
            absent = table is not None and "-" in table
            return ("different" if absent and v2_values else "not_evidenced"), False
        mapped = _mapped(table or {}, v1_values, {_map_key(v) for v in v2_values})
        return ("equal" if mapped else "different"), False
    if comparator == "value" and not v2_values and all(v is False for v in v1_values):
        # A false flag and an absent member say the same: the contract omits no-value members.
        v1_values = []
    if not v1_values:
        # The v1 side shows nothing here, so there is no entry to compare.
        return "not_evidenced", False
    if not v2_values:
        return "different", False
    if comparator in ("value", "text") and any(isinstance(v, Mapping) for v in v1_values):
        # The v1 member is a whole object, whose own members have rows of their own: the row
        # says only that its home is filled.
        if comparator == "value" or any(_text_of(v) is None for v in v1_values):
            return "equal", False
        v1_values = [_text_of(v) for v in v1_values]
        v2_values = [_text_of(v) if isinstance(v, Mapping) else v for v in v2_values]
    if comparator == "id":
        ids, labels = _v1_ids(v1_leaves)
        v2_ids = {_id_of(v) or _canon(v) for v in v2_values}
        if not ids:
            # The v1 side holds a label with no id beside it, or only v2 holds the member.
            return "different", False
        equal = set(ids) <= v2_ids
        texts = {
            _canon(leaf[2])
            for p in v2_paths
            for leaf in walk(v2, re.sub(r"\.(node|id)$", ".text", p))
        } | {
            _canon(leaf[2])
            for p in v2_paths
            for leaf in walk(v2, re.sub(r"\.(node|id)$", ".label", p))
        }
        return ("equal" if equal else "different"), bool(labels) and not set(labels) <= texts
    if comparator == "sequence":
        left = [_id_of(v) or _canon(v) for v in v1_values]
        right = [_id_of(v) or _canon(v) for v in v2_values]
        cap = _cap(" ".join(v2_paths))
        if right == left:
            return "equal", False
        cut = cap is not None and len(left) > cap and right == left[:cap]
        return ("equal" if cut else "different"), False
    left_set = sorted(_canon(v) for v in v1_values)
    right_set = sorted(_canon(v) for v in v2_values)
    if comparator == "text":
        joined = "".join(map(_canon, v1_values)) == "".join(map(_canon, v2_values))
        return ("equal" if left_set == right_set or joined else "different"), False
    # A value v2 adds beside the v1 values is a v2-only entry, not a difference.
    return ("equal" if set(left_set) <= set(right_set) else "different"), False


def _keyed_values(value: Any, paths: Sequence[str], key: str) -> dict[str, Any]:
    """The leaf at each path keyed by the `key` member of the object that holds it, a false
    flag and an absent member both reading as False."""
    out: dict[str, Any] = {}
    for path in paths:
        holder, _, leaf = path.rpartition(".")
        for _, _, found in walk(value, holder):
            for item in found if isinstance(found, list) else [found]:
                if isinstance(item, Mapping) and isinstance(name := item.get(key), str):
                    out[name] = item.get(leaf) or False
    return out


def _keyed(
    table: Mapping[str, frozenset[str]],
    v1_paths: Sequence[str],
    v2_paths: Sequence[str],
    v1: Any,
    v2: Any,
) -> Outcome:
    """Each v1 leaf against the v2 leaf whose object has the same key: the row's `map` holds
    one pair, the v1 key member and the v2 one."""
    ((v1_key, v2_keys),) = table.items()
    left = _keyed_values(v1, v1_paths, v1_key)
    if not left:
        return "not_evidenced"
    right = _keyed_values(v2, v2_paths, next(iter(v2_keys)))
    return "equal" if all(k in right and right[k] == v for k, v in left.items()) else "different"


def outcome(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> tuple[Outcome, bool]:
    """Row `row` on the pair (v1 envelope, v2 answer): its outcome, and whether a label
    beside an equal id differs. Parts are compared index by index when both paths start at
    `parts[]` and both sides have as many parts; the pair is different when any part is."""
    v1_paths = envelope_paths(row)
    v2_paths = [p.strip() for p in row["v2_path"].split("|")]
    comparator = row["comparator"]
    table = parse_map(row.get("map") or "") if comparator in ("map", "keyed") else None
    v1_parts, v2_parts = v1.get("parts") or [], v2.get("parts") or []
    in_parts = [_split_parts(p) for p in v1_paths], [_split_parts(p) for p in v2_paths]
    if (
        all(p is not None for p in in_parts[0])
        and all(p is not None for p in in_parts[1])
        and len(v1_parts) == len(v2_parts)
    ):
        results = [
            _compare(comparator, in_parts[0], in_parts[1], a, b, table)  # ty: ignore[invalid-argument-type] - the `is not None` checks above narrow both lists
            for a, b in zip(v1_parts, v2_parts, strict=True)
        ]
    else:
        results = [_compare(comparator, v1_paths, v2_paths, v1, v2, table)]
    outcomes = {r[0] for r in results}
    text_differs = any(r[1] for r in results)
    if "different" in outcomes:
        return "different", text_differs
    return ("equal" if "equal" in outcomes else "not_evidenced"), text_differs


def v1_holds(row: Mapping[str, str], v1: Mapping[str, Any]) -> bool:
    """Whether the v1 envelope holds a value at any of the row's paths."""
    return any(
        value not in (None, "", [], {})
        for path in envelope_paths(row)
        for _, _, value in walk(v1, path)
    )


# ---------------------------------------------------------------- digest keys


def years_asked(v1: Mapping[str, Any]) -> list[bool]:
    """Per v1 part, whether its request named a closed range of years, as `search` passes
    the request's own to `collect_v2`: the identity's record of the years asked is a range
    with both ends, the one ask v1's digest reads served years against. The record is the
    one v1's digest reads, the definite spec's, else the part entry's."""
    windows = [_identity(part).get("requested_window") or {} for part in v1.get("parts") or []]
    return [
        window.get("kind") == "range"
        and isinstance(window.get("start_year"), int)
        and isinstance(window.get("end_year"), int)
        for window in windows
    ]


def _identity(part: Mapping[str, Any]) -> Mapping[str, Any]:
    """A v1 part's identity: its spec's definition's, else its entry's."""
    spec_identity = ((part.get("spec") or {}).get("definition") or {}).get("identity")
    return spec_identity or (part.get("entry") or {}).get("identity") or {}


# ---------------------------------------------------------------- digest relations
#
# Exact relations between a v1 digest entry and a different v2 one, where v2's statement is
# the truer one. Each holds for one part of one pair and for nothing else.


def _part_pair(
    v1: Mapping[str, Any], v2: Mapping[str, Any], part: int
) -> tuple[Mapping[str, Any], Mapping[str, Any]] | None:
    """Part `part` of each side, when both sides hold it as definite."""
    left, right = v1.get("parts") or [], v2.get("parts") or []
    if part >= min(len(left), len(right)):
        return None
    a, b = left[part], right[part]
    if a.get("status") != "definite" or b.get("status") != "definite":
        return None
    return a, b


def merged_spec_unrated(v1: Mapping[str, Any], v2: Mapping[str, Any], part: int) -> bool:
    """Whether v1's absent confidence on `part` relates to v2's: v1 states no grade because
    the part's spec is a same-shape merge, whose merge drops the grade (the part shares its
    `spec_id` with another part of the envelope, as `same_shape.collapse_same_shape` gives
    every merged part the one spec), and v2 states no `loose_match` on the part, as the
    register's `ResolvedSpec.confidence` map relates an absent grade (`-=-`)."""
    pair = _part_pair(v1, v2, part)
    if pair is None:
        return False
    a, b = pair
    spec = a.get("spec") or {}
    spec_id = spec.get("spec_id")
    shared = sum(((p.get("spec") or {}).get("spec_id") == spec_id) for p in v1.get("parts") or [])
    return (
        (spec.get("resolved") or {}).get("confidence") is None
        and bool(spec_id)
        and shared > 1
        and not any(w.get("code") == "loose_match" for w in b.get("warnings") or [])
    )


def unelected_reading_in_words(v1: Mapping[str, Any], v2: Mapping[str, Any], part: int) -> bool:
    """Whether v1's `flagged_match` on `part` is a nearest reading that v2 states in words
    alone: v1 states no `elected_count`, so the part elected no reading and v2 names no
    dataset, as the register's `NoData.flagged_match` path (`no_data[elected_count!=]`)
    relates them, and both sides give the part one sentence."""
    sides = [(side.get("parts") or [])[part : part + 1] for side in (v1, v2)]
    if not all(sides):
        return False
    a, b = (parts[0] for parts in sides)
    no_data = a.get("no_data") or {}
    return (
        bool(no_data.get("flagged_match"))
        and no_data.get("elected_count") is None
        and b.get("status") == "no_data"
        and "dataset" not in b
        and a.get("rendered_sentence") == b.get("sentence")
    )


def _closed_span(window: object) -> tuple[int, int] | None:
    if not isinstance(window, Mapping):
        return None
    start, end = window.get("start_year"), window.get("end_year")
    return (start, end) if isinstance(start, int) and isinstance(end, int) else None


def clamped_window_served(v1: Mapping[str, Any], v2: Mapping[str, Any], part: int) -> bool:
    """Whether v1's `asked:A-B` on `part` relates to v2's `served:A-B`: v1's identity records
    the years asked as the closed range A-B after clamping them to the data (its trace's
    record of the years asked, the request's own window, is another range), and v2 states a
    `year_unavailable` departure about `when:` on the part while its exact coverage serves
    A-B. v1's digest reads the clamped years as asked; v2 says they differ from the ask."""
    pair = _part_pair(v1, v2, part)
    if pair is None:
        return False
    a, b = pair
    clamped = _closed_span(_identity(a).get("requested_window"))
    resolved = (a.get("spec") or {}).get("resolved") or {}
    asked = _closed_span((resolved.get("trace") or {}).get("requested_window"))
    coverage = b.get("coverage") or {}
    departs = any(
        (d.get("code"), d.get("about")) == ("year_unavailable", "when:")
        for d in b.get("departures") or []
    )
    return (
        clamped is not None
        and asked is not None
        and asked != clamped
        and departs
        and coverage.get("kind") == "exact"
        and (coverage.get("from"), coverage.get("to")) == clamped
    )


def _scope_labels(options: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
    """The labels of `options` by axis, the source axis left out."""
    by_axis: dict[str, set[str]] = {}
    for option in options:
        axis = option.get("axis")
        if axis and axis != "source":
            by_axis.setdefault(str(axis), set()).add(str(option.get("label")))
    return by_axis


def unavailable_scope_options_withheld(
    v1: Mapping[str, Any], v2: Mapping[str, Any], part: int
) -> bool:
    """Whether v1's other scope options on `part` relate to v2's: both sides list the same
    options on each axis (the register's `ScopeChoice.options`), and each option v1 offers
    that v2's digest leaves out v2 states `available: false`. v1 marked the option
    available; v2 says route 5 cannot apply it, so the digest offers only the others."""
    pair = _part_pair(v1, v2, part)
    if pair is None:
        return False
    a, b = pair
    choices = (((a.get("spec") or {}).get("resolved") or {}).get("scope_choices") or {}).get(
        "choices"
    ) or []
    v1_options = [
        {"axis": choice.get("axis"), "label": option.get("label")}
        for choice in choices
        for option in choice.get("options") or []
    ]
    scope = [alt for alt in b.get("alternatives") or [] if alt.get("relation") == "scope"]
    withheld = [alt for alt in scope if not alt.get("active") and not alt.get("available")]
    return (
        bool(withheld)
        and _scope_labels(v1_options) == _scope_labels(scope)
        and all(alt.get("available") is False for alt in withheld)
    )


def unit_axis_offered(v1: Mapping[str, Any], v2: Mapping[str, Any], part: int) -> str | None:
    """The label of v2's active unit option on `part` when v2 alone offers a unit choice
    there, else None. v2 states a part's unit axis as `scope` alternatives on axis `unit`, one
    of them active (the unit served) and the others ready edits to other units and price
    bases. v1 offered other price bases as `alternative_measures` on axis `unit`, and a v1
    envelope without them offered no unit choice: the relation holds where v1 has neither
    those siblings nor a `unit` scope choice, and v2 has exactly one active unit option."""
    pair = _part_pair(v1, v2, part)
    if pair is None:
        return None
    a, b = pair
    resolved = (a.get("spec") or {}).get("resolved") or {}
    v1_choices = (resolved.get("scope_choices") or {}).get("choices") or []
    v1_siblings = resolved.get("alternative_measures") or []
    if any(c.get("axis") == "unit" for c in v1_choices) or any(
        s.get("axis") == "unit" for s in v1_siblings
    ):
        return None
    active = [
        alt
        for alt in b.get("alternatives") or []
        if (alt.get("relation"), alt.get("axis"), alt.get("active")) == ("scope", "unit", True)
    ]
    return str(active[0].get("label")) if len(active) == 1 else None


def related_keys(
    v1: Mapping[str, Any], v2: Mapping[str, Any], part: int
) -> tuple[set[str], set[str]]:
    """The digest keys of `part` the window relation pairs, v1's and v2's."""
    if not clamped_window_served(v1, v2, part):
        return set(), set()
    start, end = _closed_span(_identity(v1["parts"][part]).get("requested_window")) or (0, 0)
    return {f"asked:{start}-{end}"}, {f"served:{start}-{end}"}


def digest_keys(entries: DigestEntries) -> list[set[str]]:
    """Per part, what the digest offers, as the `kind:id` keys of dfo-apis's `may_differ`
    (`replay_v1_v2.KEY_KINDS`): the dataset, candidates, measure alternatives, nearest
    readings and active scope options it offers, the publisher codes it prints, a definite
    spec's served years (`asked:` where they read as the years asked, else `served:`), and the
    codes of the refusal, departures and warnings it prints. Read from the entries `render`
    writes, so a key is here exactly when the digest shows it."""
    out: list[set[str]] = []
    for part in entries.parts:
        keys = {f"warning:{w.code}" for w in part.warnings if w.code}
        keys |= {f"departure:{d.code}" for d in part.departures}
        body = part.body
        if isinstance(body, DefiniteEntry):
            keys.add(f"dataset:{body.spec.spec_id}")
            keys |= {f"code:{c.code}" for c in body.spec.measure.source_codes}
            if (served := body.spec.served) is not None:
                kind = "asked" if body.spec.served_is_asked else "served"
                keys.add(f"{kind}:{served[0]}-{served[1]}")
            if body.measure_choice is not None:
                keys |= {f"measure:{a.spec_id}" for a in body.measure_choice.alternatives}
            keys |= {f"scope:{c.axis}:{c.active_label}" for c in body.scope_choices}
        elif isinstance(body, CandidatesEntry):
            keys |= {f"candidate:{s.spec_id}" for s in body.specs}
        elif isinstance(body, NoDataEntry):
            if body.reason:
                keys.add(f"refusal:{body.reason}")
            keys |= {f"nearest:{n.spec.spec_id}" for n in body.nearest}
        elif isinstance(body, UnsupportedEntry) and body.code:
            keys.add(f"refusal:{body.code}")
        out.append(keys)
    return out
