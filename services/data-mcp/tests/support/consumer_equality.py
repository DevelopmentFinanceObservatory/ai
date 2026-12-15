"""Judge whether a v1 search answer and its v2 projection show a consumer the same entries.

A mirror of dfo-apis's `scripts/consumer_equality.py`, which the fixture generator runs to
count each row in `tests/fixtures-v2/manifest.json`. The rows come from
`tests/fixtures-v2/equality.json`. `outcome` applies one row to one pair of a v1 envelope and
a v2 answer. `offered_sets` compares, per part, the things five surfaces offer, keyed by kind
and id; `ai_digest_keys` and `digest_keys` below read the `ai_digest` surface.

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
- `sequence` exact up to the contract's caps, and `text` exact or equal when joined;
- rows whose `blocked` is `step 4 route 6`, `v1 route` or `derived` are counted, never
  compared; a `derived` row names the test that holds its cases.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal

from data_mcp.search.digest import CandidatesEntry, DefiniteEntry, DigestEntries, NoDataEntry
from data_mcp.search.digest_v2 import _NOT_LISTED

ROUTE_7 = "route 7"
"""The `v2_path` of a row compared against route 7's option pages."""

Outcome = Literal["equal", "different", "not_evidenced"]

CAPS = {"measure": 3, "related": 5, "nearest": 3, "alternate": 1, "scope": 6, "candidates": 10}
"""The contract's caps: alternatives per relation (scope per axis) and candidates per part."""

_ID_KEYS = ("ref", "node", "id", "spec_id", "dcid", "key", "measured_property")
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
    items = child.values() if many == "{}" and isinstance(child, Mapping) else child
    if not isinstance(items, list | tuple) and not (many == "{}" and isinstance(child, Mapping)):
        return
    for item in items or ():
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
        found = value.get("text") or value.get("label")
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
    v1_leaves = [leaf for p in v1_paths for leaf in walk(v1, p)]
    v2_leaves = [leaf for p in v2_paths for leaf in walk(v2, p)]
    v1_values = [v for v in _flat(v1_leaves) if v not in (None, "", [], {})]
    v2_values = [v for v in _flat(v2_leaves) if v not in (None, "", [], {})]
    if comparator == "map":
        if not v1_values:
            return "not_evidenced", False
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
        if comparator == "value" or not all(_text_of(v) for v in v1_values):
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


def outcome(
    row: Mapping[str, str], v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> tuple[Outcome, bool]:
    """Row `row` on the pair (v1 envelope, v2 answer): its outcome, and whether a label
    beside an equal id differs. Parts are compared index by index when both paths start at
    `parts[]` and both sides have as many parts; the pair is different when any part is."""
    v1_paths = envelope_paths(row)
    v2_paths = [p.strip() for p in row["v2_path"].split("|")]
    comparator = row["comparator"]
    table = parse_map(row.get("map") or "") if comparator == "map" else None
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


# ---------------------------------------------------------------- offered sets

Key = tuple[str, str | None]
SURFACES = ("measure_menu", "also_available", "no_data_callout", "why_panel", "ai_digest")
DIGEST_NOT_LISTED = _NOT_LISTED
"""The warning codes the v2 digest keeps off its warning list, printing their facts elsewhere."""


def _spec_id(spec: Any) -> str | None:
    if not isinstance(spec, Mapping):
        return None
    definition = spec.get("definition") or {}
    return spec.get("spec_id") or spec.get("id") or definition.get("spec_id")


def _spec(part: Mapping[str, Any]) -> Mapping[str, Any]:
    """The Spec a part states: its own, else the reading its no_data refusal elected."""
    return part.get("spec") or (part.get("no_data") or {}).get("flagged_match") or {}


def _resolved(part: Mapping[str, Any]) -> Mapping[str, Any]:
    return _spec(part).get("resolved") or {}


def _slot_key(slot: Mapping[str, Any]) -> str:
    """The slot's binding ref, `axis:property`."""
    key = slot.get("key") or {}
    return f"{key.get('axis')}:{_id_of(key.get('property')) or ''}"


def _slot_node(binding: Mapping[str, Any]) -> str | None:
    """The node a slot binding names: its one value's node, else its set's group."""
    value = (binding.get("value") or {}).get("ref")
    return _id_of(value) if value else _id_of(binding.get("set_ref"))


def _v1_part(part: Mapping[str, Any]) -> dict[str, list[Key]]:
    res = _resolved(part)
    nd = part.get("no_data") or {}
    unsupported = part.get("unsupported") or {}
    measure = [("measure", _spec_id(m)) for m in res.get("alternative_measures") or []][:3]
    related = [("related", _spec_id(m)) for m in res.get("related_measures") or []][:5]
    readings = [("nearest", _spec_id(n)) for n in nd.get("nearest_real") or []][:3]
    if alternate := nd.get("alternate_match"):
        readings.append(("alternate", _spec_id(alternate)))
    # A gate is the code only where it refines no_observations (`projection.refusal_code`).
    gate = nd.get("gate") if nd.get("reason") == "no_observations" else None
    code = gate or nd.get("reason") or nd.get("category") or unsupported.get("code")
    callout: list[Key] = [("refusal", code), *readings] if code else readings
    plan = res.get("sentence_plan") or []
    nodes = {ref for tok in plan for ref in tok.get("entity_refs") or []}
    nodes |= {e["ref"] for e in res.get("entities") or [] if e.get("ref")}
    nodes |= {g["ref"] for g in (res.get("entity_groups") or {}).values() if (g or {}).get("ref")}
    nodes |= {f["ref"] for f in (res.get("facets") or {}).values() if f.get("ref")}
    nodes |= {n for n in [_id_of((res.get("shape") or {}).get("measured_property"))] if n}
    # A slot is a node of the panel where the sentence names it; the others are the
    # measure's own partition, which the definition holds.
    named = {tok.get("binding_ref") for tok in plan if tok.get("text")}
    nodes |= {
        n
        for s in res.get("slots") or []
        if _slot_key(s) in named and (n := _slot_node(s.get("binding") or {}))
    }
    assumptions = [("assumption", a.get("kind")) for a in part.get("assumptions") or []]
    departures = [("departure", d.get("code")) for d in part.get("departures") or []]
    sources = [("source", s.get("key")) for s in part.get("sources") or [] if s.get("key")]
    why = sorted({("node", n) for n in nodes} | set(assumptions) | set(departures) | set(sources))
    candidates = [
        ("candidate", _spec_id(s)) for s in (part.get("candidates") or {}).get("specs") or []
    ]
    datasets = [("dataset", _spec_id(_spec(part)))] if _spec(part) else []
    actives = [
        ("scope", f"{c.get('axis')}:{o.get('label')}")
        for c in (res.get("scope_choices") or {}).get("choices") or []
        for o in c.get("options") or []
        if o.get("option_id") == c.get("active")
    ]
    # ai's v1 digest lists the part's warnings alone; it has no reader for the stat_vars flags.
    warnings = [("warning", w.get("code")) for w in part.get("warnings") or []]
    digest = sorted(
        {*datasets, *candidates, *measure, *related, *readings, *actives, *warnings}
        | set(departures)
        | set(assumptions)
    )
    return {
        "measure_menu": measure,
        "also_available": related,
        "no_data_callout": callout,
        "why_panel": why,
        "ai_digest": digest,
    }


def _v2_part(part: Mapping[str, Any]) -> dict[str, list[Key]]:
    alternatives = part.get("alternatives") or []
    refusal = part.get("refusal") or {}

    def ids(relation: str) -> list[Key]:
        return [
            (relation, (a.get("dataset") or {}).get("id") or a.get("node"))
            for a in alternatives
            if a.get("relation") == relation
        ]

    readings = ids("nearest") + ids("alternate")
    code = refusal.get("code")
    callout: list[Key] = [("refusal", code), *readings] if code else readings
    nodes = {t["node"] for t in part.get("tokens") or [] if t.get("node")}
    assumptions = [("assumption", a.get("code")) for a in part.get("assumptions") or []]
    departures = [("departure", d.get("code")) for d in part.get("departures") or []]
    sources = [
        ("source", a["node"])
        for a in alternatives
        if a.get("relation") == "scope" and a.get("axis") == "source" and a.get("node")
    ]
    why = sorted({("node", n) for n in nodes} | set(assumptions) | set(departures) | set(sources))
    candidates = [
        ("candidate", (c.get("dataset") or {}).get("id")) for c in part.get("candidates") or []
    ]
    datasets = [("dataset", part["dataset"]["id"])] if part.get("dataset") else []
    actives = [
        ("scope", f"{a.get('axis')}:{a.get('label')}")
        for a in alternatives
        if a.get("relation") == "scope" and a.get("active") and a.get("axis") != "source"
    ]
    warnings = [
        ("warning", code)
        for w in part.get("warnings") or []
        if (code := w.get("code")) not in DIGEST_NOT_LISTED
    ]
    digest = sorted(
        {
            *datasets,
            *candidates,
            *ids("measure"),
            *ids("related"),
            *readings,
            *actives,
            *warnings,
        }
        | set(departures)
        | set(assumptions)
    )
    return {
        "measure_menu": ids("measure"),
        "also_available": ids("related"),
        "no_data_callout": callout,
        "why_panel": why,
        "ai_digest": digest,
    }


def offered_sets(
    v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> dict[str, list[tuple[list[Key], list[Key]]]]:
    """Per surface, per part in order, the keys v1 offers and the keys v2 offers. A surface is
    the same on a part when the two lists are equal; ordered surfaces (the menus and the
    callout) compare in order, the others are sorted."""
    v1_parts = [_v1_part(p) for p in v1.get("parts") or []]
    v2_parts = [_v2_part(p) for p in v2.get("parts") or []]
    out: dict[str, list[tuple[list[Key], list[Key]]]] = {s: [] for s in SURFACES}
    for index in range(max(len(v1_parts), len(v2_parts))):
        left = v1_parts[index] if index < len(v1_parts) else {key: [] for key in SURFACES}
        right = v2_parts[index] if index < len(v2_parts) else {key: [] for key in SURFACES}
        for surface in SURFACES:
            out[surface].append((list(left[surface]), list(right[surface])))
    return out


def ai_digest_keys(
    v1: Mapping[str, Any], v2: Mapping[str, Any]
) -> list[tuple[list[Key], list[Key]]]:
    """`offered_sets(v1, v2)["ai_digest"]`."""
    return offered_sets(v1, v2)["ai_digest"]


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
