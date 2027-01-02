"""An identity document read alike for both versions, and its years written back.

A version 1 identity is the engine projection itself: `shape {kind, id | measured_property,
...}`, `slots`, `entities` keyed by engine role (`origin`, `destination`,
`observationAbout`), `open_roles`, `requested_window {kind, start_year, end_year,
include}` and `facets`, with a requested unit under `facets.unit.request`. A version 2
identity (dfo-apis `contract/identity-v2/definition.schema.json`, `"identity_version": 2`)
states the public form: `shape {measure | variable, ..., slots}`, `roles` keyed by public
role (`provider`, `recipient`, `place`), `window {kind, from, to, include}` and a top-level
`unit`.

`engine_view` is the one reader: a version 1 identity as it stands, a version 2 one as
dfo-apis expands it (`dfo_apis.stores.specs.definition.engine_definition`), so a reader
takes the engine members of either. `dataset_view` is the version 1 identity of the
dataset less its years: a version 1 identity byte for byte as it states itself, a
version 2 one as its engine view under the version 1 marker, so keys hashed from it
(`harness.cards.units.price_decisions.part_key`) stay as they were for version 1 and
match across versions. An identity posted to Search is the one stated, never a view.

The view never raises. On a document dfo-apis refuses, it leaves out each slot or facet
binding and each open role it cannot read (`unread_slots` names the slots), and keeps every other member as written: an
unknown role, facet axis or window member, a `variable` beside `slots`, or both a
top-level `unit` and `facets.unit`, where the top-level `unit` wins.

The window functions read the years through the view: `identity_window` in the engine
form, `definition_window` for a version 2 `window` member on its own, `same_window` to
compare, and `with_window` and `without_window` to write and drop
them in the identity's own form. A version 2 window reads with its `include` in the
canonical form (sorted, no repeats, an empty one as none); a version 1 window as stated,
since its spec_id hashes `include` in the order written.

No module but this one names an identity's members.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# The version marker a version 1 identity states (`data_mcp.definitions.identity`).
V1_VERSION = "spec1"

# The member each version states its years under.
V1_WINDOW_KEY = "requested_window"
V2_WINDOW_KEY = "window"

# Engine role names by public name, and the parties an open role may name
# (`engine_definition`'s `ENGINE_ROLES` and `PARTIES`).
_ENGINE_ROLES = {"provider": "origin", "recipient": "destination", "place": "observationAbout"}
_PARTIES = frozenset({"provider", "recipient"})

# Engine shape fields by public name (`SHAPE_FIELDS`, reversed).
_SHAPE_FIELDS = {
    "measure": "measured_property",
    "population_type": "population_type",
    "stat_type": "stat_type",
    "measurement_qualifier": "measurement_qualifier",
    "measurement_denominator": "measurement_denominator",
}

# A version 2 window's year members and the engine members they map to.
_YEARS = {"from": "start_year", "to": "end_year"}

# What a version 2 identity stating no window asks for.
_V2_DEFAULT_WINDOW = {"kind": "all"}


def is_version_2(identity: Mapping[str, Any]) -> bool:
    """Whether `identity` states `"identity_version": 2`, as
    `data_mcp.definitions.identity.identity_version` reads it."""
    version = identity.get("identity_version")
    return type(version) is int and version == 2


def window_key(identity: Mapping[str, Any]) -> str:
    """The member `identity` states its years under."""
    return V2_WINDOW_KEY if is_version_2(identity) else V1_WINDOW_KEY


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _currency_role(value: Mapping[str, Any]) -> dict[str, Any]:
    """`value` with each currency role named by its engine role."""
    result = dict(value)
    for field in ("currency", "national_currency"):
        role = result.get(field)
        if isinstance(role, Mapping) and isinstance(role.get("role"), str):
            result[field] = {"role": _ENGINE_ROLES.get(role["role"], role["role"])}
    return result


def _binding(  # noqa: PLR0911 -- one return per binding form, as dfo-apis reads them
    value: Any, *, facet: bool = False
) -> dict[str, Any] | None:
    """The engine binding of a public slot or facet value (`engine_definition._binding`),
    `None` for one it cannot read."""
    if value is None and not facet:
        return {"state": "unbound"}
    if isinstance(value, str) or value is None:
        return {"state": "value", "ref": value}
    stated = _mapping(value)
    only = next(iter(stated)) if len(stated) == 1 else None
    if only == "set":
        return {"state": "set", "refs": stated["set"]}
    if not facet and only == "exact":
        return {"state": "exact", "ref": stated["exact"]}
    if not facet and only == "absent" and stated["absent"] is True:
        return {"state": "absent"}
    if facet and only == "national_currency":
        return {"state": "value", **_currency_role(stated)}
    return None


def _engine_shape(shape: Mapping[str, Any]) -> dict[str, Any]:
    if "variable" in shape:
        return {"kind": "stat_var", "id": shape["variable"]}
    engine = {"kind": "statvar_schema"}
    engine.update({key: shape[name] for name, key in _SHAPE_FIELDS.items() if name in shape})
    return engine


def _engine_view(doc: Mapping[str, Any]) -> dict[str, Any]:
    shape = _mapping(doc.get("shape"))
    window = _mapping(doc.get(V2_WINDOW_KEY, _V2_DEFAULT_WINDOW))
    opened = doc.get("open_roles")
    facets = _mapping(doc.get("facets"))
    view: dict[str, Any] = {
        "identity_version": doc.get("identity_version"),
        "shape": _engine_shape(shape),
        "slots": [
            {"property": key, "binding": binding}
            for key, value in _mapping(shape.get("slots")).items()
            if (binding := _binding(value)) is not None
        ],
        "entities": {
            _ENGINE_ROLES.get(key, key): refs for key, refs in _mapping(doc.get("roles")).items()
        },
        "open_roles": [
            _ENGINE_ROLES[role]
            for role in (opened if isinstance(opened, list) else ())
            if isinstance(role, str) and role in _PARTIES
        ],
        V1_WINDOW_KEY: {
            _YEARS.get(key, key): value
            for key, value in window.items()
            if value is not None or key not in _YEARS
        },
        "facets": {
            ("measurementMethod" if axis == "measurement_method" else axis): binding
            for axis, value in facets.items()
            if (binding := _binding(value, facet=True)) is not None
        },
    }
    if isinstance(unit := doc.get("unit"), Mapping):
        view["facets"]["unit"] = {"state": "value", "request": _currency_role(unit)}
    for key in ("family", "party_totals"):
        if key in doc:
            view[key] = doc[key]
    return view


def engine_view(identity: Mapping[str, Any]) -> Mapping[str, Any]:
    """`identity` in the engine form: itself for version 1, the expansion dfo-apis
    reads a version 2 identity as (`engine_definition`) otherwise. A view for reading."""
    return _engine_view(identity) if is_version_2(identity) else identity


def unread_slots(identity: Mapping[str, Any]) -> list[str]:
    """The properties of the slots a version 2 `identity` binds in a form the view
    cannot read, which `engine_view` leaves out; none for a version 1 identity."""
    if not is_version_2(identity):
        return []
    slots = _mapping(_mapping(identity.get("shape")).get("slots"))
    return [str(key) for key, value in slots.items() if _binding(value) is None]


def dataset_view(identity: Mapping[str, Any]) -> dict[str, Any]:
    """The version 1 identity of the dataset `identity` states, less its years: what one
    dataset states over every window and in either identity version. A version 1
    identity keeps every other member as stated, its version included."""
    if not is_version_2(identity):
        return without_window(identity)
    view = {key: value for key, value in engine_view(identity).items() if key != V1_WINDOW_KEY}
    return {**view, "identity_version": V1_VERSION}


def _canonical_include(window: dict[str, Any]) -> dict[str, Any]:
    """`window` with its `include` sorted and without repeats, and none for an empty one."""
    include = window.pop("include", None)
    if isinstance(include, list | tuple) and include:
        window["include"] = sorted(set(include))
    elif include is not None and not isinstance(include, list | tuple):
        window["include"] = include
    return window


def identity_window(identity: Mapping[str, Any]) -> dict[str, Any] | None:
    """The years `identity` asks for, in the engine form. `None` when a version 1
    identity states none, or either states them as no object."""
    if is_version_2(identity) and not isinstance(
        identity.get(V2_WINDOW_KEY, _V2_DEFAULT_WINDOW), Mapping
    ):
        return None
    stated = engine_view(identity).get(V1_WINDOW_KEY)
    if not isinstance(stated, Mapping):
        return None
    return _canonical_include(dict(stated)) if is_version_2(identity) else dict(stated)


def definition_window(window: object) -> dict[str, Any] | None:
    """`window`, the `window` member of a version 2 identity, in the engine form, as
    `identity_window` reads an identity stating it. `None` for no object."""
    return identity_window({"identity_version": 2, V2_WINDOW_KEY: window})


def same_window(identity: Mapping[str, Any], window: Mapping[str, Any]) -> bool:
    """Whether `identity` asks for `window`, a window of the engine form: as written
    for a version 1 identity, in the canonical form for a version 2 one."""
    stated = identity_window(identity)
    if not is_version_2(identity):
        return stated == dict(window)
    return stated == _canonical_include(dict(window))


def without_window(identity: Mapping[str, Any]) -> dict[str, Any]:
    """`identity` less its years, in either version: what a dataset and every copy of
    it over another window share."""
    key = window_key(identity)
    return {k: v for k, v in identity.items() if k != key}


def with_window(identity: Mapping[str, Any], window: Mapping[str, Any] | None) -> dict[str, Any]:
    """`identity` asking for `window`, a window of the engine form, in place of its own
    years, written in the identity's own form. `None` drops its years."""
    edited = without_window(identity)
    if window is None:
        return edited
    if not is_version_2(identity):
        edited[V1_WINDOW_KEY] = dict(window)
        return edited
    names = {engine: public for public, engine in _YEARS.items()}
    edited[V2_WINDOW_KEY] = {
        names.get(key, key): value
        for key, value in window.items()
        if value is not None or key not in names
    }
    return edited
