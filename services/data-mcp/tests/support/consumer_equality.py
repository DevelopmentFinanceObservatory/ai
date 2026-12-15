"""Judge one consumer-equality register row on one pair of a v1 envelope and its v2 answer.

A mirror of dfo-apis's `scripts/consumer_equality.py` (`walk`, `outcome`, `v1_holds`), which
the fixture generator runs to count each row in `tests/fixtures-v2/manifest.json`. The rows
come from `tests/fixtures-v2/equality.json`. A row path is dotted segments: `[]` walks a list,
`{}` a map's values, `[k=v,...]` keeps the items whose members equal those values, and
`[k!=v]` the items whose member is not `v` (absent reads as empty). `a | b` in `v2_path`
reads both. Comparators:

- `id`: every id the v1 side names is among the v2 ids; a label or text leaf names the id
  of its object. A label beside an equal id that v2 words otherwise is `text_differs`.
- `value`: every v1 value is among the v2 values; a false flag equals an absent member.
- `sequence`: the ids or values in order, or the v2 list is the v1 list cut at the
  contract's cap for the relation.
- `text`: the same strings, as a set or joined.
- `map`: each v1 value has a key in the row's map and one of its v2 values is at the path,
  or nothing is for `-`.

`ai_digest_keys` mirrors `offered_sets(v1, v2)["ai_digest"]` there: per part, the things the
digest offers, keyed by kind and id or code. `digest_keys` reads the same kinds from the
digest's own entries (`data_mcp.search.digest.DigestEntries`), for the kinds those entries
hold.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

from data_mcp.search.digest import CandidatesEntry, DefiniteEntry, DigestEntries, NoDataEntry

Outcome = Literal["equal", "different", "not_evidenced"]

ROUTE_7 = "route 7"
"""The `v2_path` of a row compared against route 7's option pages, which only dfo-apis runs."""

CAPS = {"measure": 3, "related": 5, "nearest": 3, "alternate": 1, "scope": 6, "candidates": 10}

_ID_KEYS = ("ref", "node", "id", "spec_id", "dcid", "measured_property")
_SEGMENT = re.compile(r"^(?P<name>[A-Za-z_]*)(?:(?P<all>\[\]|\{\})|\[(?P<where>[^\]]+)\])?$")
_EMPTY: tuple[Any, ...] = (None, "", [], {})


def _parse(segment: str) -> tuple[str, str | None, dict[str, str]]:
    match = _SEGMENT.match(segment)
    if match is None:
        raise ValueError(f"not a path segment: {segment!r}")
    where = dict(w.split("=", 1) for w in (match["where"] or "").split(",") if w)
    return match["name"], match["all"] or ("[]" if where else None), where


def _keeps(item: Any, where: Mapping[str, str]) -> bool:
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
    """Every leaf `path` reaches under `value`, as (parent object, key, value)."""
    yield from _walk(value, path.split(".") if path else [], None, "")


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
    if many == "{}" and isinstance(child, Mapping):
        items: Any = list(child.values())
    elif isinstance(child, list | tuple):
        items = child
    else:
        return
    for item in items:
        if not where or _keeps(item, where):
            yield from _walk(item, rest, value, name)


def envelope_paths(row: Mapping[str, str]) -> list[str]:
    """The row's v1 paths that read the envelope; a stream event's path reads none."""
    return [p for p in row["v1_paths"].split() if all(_SEGMENT.match(s) for s in p.split("."))]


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
        found = value.get("text") or value.get("label")
        return found if isinstance(found, str) else None
    return value if isinstance(value, str) else None


def _flat(leaves: Sequence[tuple[Any, str, Any]]) -> list[Any]:
    out: list[Any] = []
    for _, _, value in leaves:
        listed = isinstance(value, list) and value and not isinstance(value[0], int)
        out += value if listed else [value]
    return out


def _cap(v2_path: str) -> int | None:
    for relation in ("measure", "related", "nearest", "alternate", "scope"):
        if f"relation={relation}" in v2_path:
            return CAPS[relation]
    return CAPS["candidates"] if "candidates[]" in v2_path else None


def parse_map(text: str) -> dict[str, frozenset[str]]:
    """A row's `map` column: each v1 value and the v2 values it may become."""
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
    table: Mapping[str, frozenset[str]] | None,
) -> tuple[Outcome, bool]:
    v1_leaves = [leaf for p in v1_paths for leaf in walk(v1, p)]
    v2_leaves = [leaf for p in v2_paths for leaf in walk(v2, p)]
    v1_values = [v for v in _flat(v1_leaves) if v not in _EMPTY]
    v2_values = [v for v in _flat(v2_leaves) if v not in _EMPTY]
    if comparator == "map":
        if not v1_values:
            return "not_evidenced", False
        mapped = _mapped(table or {}, v1_values, {_map_key(v) for v in v2_values})
        return ("equal" if mapped else "different"), False
    if comparator == "value" and not v2_values and all(v is False for v in v1_values):
        v1_values = []
    if not v1_values:
        return "not_evidenced", False
    if not v2_values:
        return "different", False
    if comparator in ("value", "text") and any(isinstance(v, Mapping) for v in v1_values):
        if comparator == "value" or not all(_text_of(v) for v in v1_values):
            return "equal", False
        v1_values = [_text_of(v) for v in v1_values]
        v2_values = [_text_of(v) if isinstance(v, Mapping) else v for v in v2_values]
    if comparator == "id":
        ids, labels = _v1_ids(v1_leaves)
        if not ids:
            return "different", False
        v2_ids = {_id_of(v) or _canon(v) for v in v2_values}
        texts = {
            _canon(leaf[2])
            for p in v2_paths
            for suffix in (".text", ".label")
            for leaf in walk(v2, re.sub(r"\.(node|id)$", suffix, p))
        }
        equal = set(ids) <= v2_ids
        return ("equal" if equal else "different"), bool(labels) and not set(labels) <= texts
    if comparator == "sequence":
        left = [_id_of(v) or _canon(v) for v in v1_values]
        right = [_id_of(v) or _canon(v) for v in v2_values]
        if right == left:
            return "equal", False
        cap = _cap(" ".join(v2_paths))
        cut = cap is not None and len(left) > cap and right == left[:cap]
        return ("equal" if cut else "different"), False
    left_set = sorted(_canon(v) for v in v1_values)
    right_set = sorted(_canon(v) for v in v2_values)
    if comparator == "text":
        joined = "".join(map(_canon, v1_values)) == "".join(map(_canon, v2_values))
        return ("equal" if left_set == right_set or joined else "different"), False
    return ("equal" if set(left_set) <= set(right_set) else "different"), False


def _in_parts(path: str) -> str | None:
    return path.removeprefix("parts[].") if path.startswith("parts[].") else None


def outcome(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> tuple[Outcome, bool]:
    """Row `row` on the pair: its outcome, and whether a label beside an equal id differs.
    Parts compare index by index when every path starts at `parts[]` and both sides hold as
    many parts; the pair is different when any part is."""
    v1_paths = envelope_paths(row)
    v2_paths = [p.strip() for p in row["v2_path"].split("|")]
    comparator = row["comparator"]
    table = parse_map(row.get("map") or "") if comparator == "map" else None
    v1_parts, v2_parts = v1.get("parts") or [], v2.get("parts") or []
    left = [_in_parts(p) for p in v1_paths]
    right = [_in_parts(p) for p in v2_paths]
    left_in = [p for p in left if p is not None]
    right_in = [p for p in right if p is not None]
    if len(left_in) == len(left) and len(right_in) == len(right) and len(v1_parts) == len(v2_parts):
        results = [
            _compare(comparator, left_in, right_in, a, b, table)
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
        value not in _EMPTY for path in envelope_paths(row) for _, _, value in walk(v1, path)
    )


# ---------------------------------------------------------------- offered sets

Key = tuple[str, str]


def _spec_id(spec: Any) -> str | None:
    if not isinstance(spec, Mapping):
        return None
    definition = spec.get("definition") or {}
    return spec.get("spec_id") or spec.get("id") or definition.get("spec_id")


def _v1_digest(part: Mapping[str, Any]) -> list[Key]:
    res = ((part.get("spec") or {}).get("resolved")) or {}
    nd = part.get("no_data") or {}
    measure = [("measure", _spec_id(m)) for m in res.get("alternative_measures") or []][:3]
    related = [("related", _spec_id(m)) for m in res.get("related_measures") or []][:5]
    unsupported = part.get("unsupported") or {}
    callout: list[Key] = []
    if code := nd.get("reason") or nd.get("category") or unsupported.get("code"):
        callout.append(("refusal", code))
    callout += [("nearest", _spec_id(n)) for n in nd.get("nearest_real") or []][:3]
    if alternate := nd.get("alternate_match"):
        callout.append(("alternate", _spec_id(alternate)))
    assumptions = {("assumption", a.get("kind")) for a in part.get("assumptions") or []}
    departures = {("departure", d.get("code")) for d in part.get("departures") or []}
    candidates = [
        ("candidate", _spec_id(s)) for s in (part.get("candidates") or {}).get("specs") or []
    ]
    datasets = [("dataset", _spec_id(part.get("spec")))] if part.get("spec") else []
    actives = [
        ("scope", f"{c.get('axis')}:{o.get('label')}")
        for c in (res.get("scope_choices") or {}).get("choices") or []
        for o in c.get("options") or []
        if o.get("option_id") == c.get("active")
    ]
    warnings = [("warning", w.get("code")) for w in part.get("warnings") or []]
    # The first callout entry is the refusal, which the digest does not offer.
    keys = {*datasets, *candidates, *measure, *related, *callout[1:], *actives, *warnings}
    return sorted(keys | departures | assumptions)


def _v2_digest(part: Mapping[str, Any]) -> list[Key]:
    alternatives = part.get("alternatives") or []

    def ids(relation: str) -> list[Key]:
        return [
            (relation, (a.get("dataset") or {}).get("id") or a.get("node"))
            for a in alternatives
            if a.get("relation") == relation
        ]

    refusal = part.get("refusal") or {}
    callout: list[Key] = [("refusal", refusal["code"])] if refusal.get("code") else []
    callout += ids("nearest") + ids("alternate")
    assumptions = {("assumption", a.get("code")) for a in part.get("assumptions") or []}
    departures = {("departure", d.get("code")) for d in part.get("departures") or []}
    candidates = [
        ("candidate", (c.get("dataset") or {}).get("id")) for c in part.get("candidates") or []
    ]
    datasets = [("dataset", part["dataset"]["id"])] if part.get("dataset") else []
    actives = [
        ("scope", f"{a.get('axis')}:{a.get('label')}")
        for a in alternatives
        if a.get("relation") == "scope" and a.get("active") and a.get("axis") != "source"
    ]
    warnings = [("warning", w.get("code")) for w in part.get("warnings") or []]
    keys = {
        *datasets,
        *candidates,
        *ids("measure"),
        *ids("related"),
        *callout[1:],
        *actives,
        *warnings,
    }
    return sorted(keys | departures | assumptions)


def ai_digest_keys(
    v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> list[tuple[list[Key], list[Key]]]:
    """`offered_sets(v1, v2)["ai_digest"]`: per part in order, the keys v1 offers and the
    keys v2 offers, each sorted. A part one side lacks offers nothing."""
    left = [_v1_digest(p) for p in v1.get("parts") or []]
    right = [_v2_digest(p) for p in v2.get("parts") or []]
    count = max(len(left), len(right))
    left += [[] for _ in range(count - len(left))]
    right += [[] for _ in range(count - len(right))]
    return list(zip(left, right, strict=True))


def digest_keys(entries: DigestEntries) -> list[list[Key]]:
    """Per part, the `ai_digest_keys` kinds the digest's entries hold, sorted: the dataset,
    candidates, measure alternatives, nearest readings, active scope options and warning
    codes. Departures (held as text) and assumptions (not held) are compared in tier 1."""
    out: list[list[Key]] = []
    for part in entries.parts:
        keys: set[Key] = {("warning", w.code) for w in part.warnings if w.code}
        body = part.body
        if isinstance(body, DefiniteEntry):
            keys.add(("dataset", body.spec.spec_id))
            if body.measure_choice is not None:
                keys |= {("measure", a.spec_id) for a in body.measure_choice.alternatives}
            keys |= {("scope", f"{c.axis}:{c.active_label}") for c in body.scope_choices}
        elif isinstance(body, CandidatesEntry):
            keys |= {("candidate", s.spec_id) for s in body.specs}
        elif isinstance(body, NoDataEntry):
            keys |= {("nearest", n.spec.spec_id) for n in body.nearest}
        out.append(sorted(keys))
    return out
