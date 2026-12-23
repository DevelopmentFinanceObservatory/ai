"""Version 2 identities for tests, taken from the dfo-apis contract.

`definition.schema.json`, `derived.schema.json` and `vectors.json` are copies of the
files of those names in dfo-apis `contract/identity-v2/` at `SOURCE_REV`. A test builds
a version 2 identity from a vector (`vector`) and edits it through `edited`, which
refuses an edit the schema does not admit, so a version 2 identity in a test is one
apis could have issued.

`engine.json` pairs each definition vector, and five further definitions it states
itself (stat_var shapes, `set` and `exact` bindings, the `place` role, a
`national_currency` facet, qualifier and denominator), with the engine form dfo-apis'
`dfo_apis.stores.specs.definition.engine_definition` expands it to at `SOURCE_REV`,
written by running that function over them (`engine_definition_of`, `engine_form`).
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema
from common.apis.identity_view import without_window

# The dfo-apis revision the files are copied from, and `engine.json` written at.
SOURCE_REV = "ab53a309903fb9d7bf14792ad1ac31c8b0929516"

_HERE = Path(__file__).parent


@cache
def _schema(name: str) -> dict[str, Any]:
    return json.loads((_HERE / name).read_text())


@cache
def _vectors() -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in json.loads((_HERE / "vectors.json").read_text())}


def vector_names() -> tuple[str, ...]:
    """The names of the contract's vectors, in file order."""
    return tuple(_vectors())


def vector(name: str) -> dict[str, Any]:
    """A fresh copy of the identity the contract vector `name` posts."""
    return copy.deepcopy(_vectors()[name]["definition"])


def vector_spec_id(name: str) -> str:
    """The spec_id apis issues for the contract vector `name`."""
    return _vectors()[name]["id"]


def validate(identity: Any) -> None:
    """Check `identity` against the contract's schema for its kind: the derived schema
    for an identity stating `steps`, else the definition schema.

    Raises:
        jsonschema.ValidationError: If the schema does not admit `identity`.
    """
    derived = isinstance(identity, dict) and "steps" in identity
    schema = _schema("derived.schema.json" if derived else "definition.schema.json")
    jsonschema.validate(identity, schema, cls=jsonschema.Draft202012Validator)


def edited(name: str, **members: Any) -> dict[str, Any]:
    """The contract vector `name` with `members` in place of its own, checked against
    the schema.

    Raises:
        jsonschema.ValidationError: If the schema does not admit the edited identity.
    """
    identity = {**vector(name), **members}
    validate(identity)
    return identity


def made(**members: Any) -> dict[str, Any]:
    """The contract vector `no-family` with `members` in place of its own, checked
    against the schema. Its `window` stays only where `members` states one."""
    identity = edited("no-family", **members)
    return identity if "window" in members else without_window(identity)


@cache
def _engine_pairs() -> dict[str, dict[str, Any]]:
    stored = json.loads((_HERE / "engine.json").read_text())
    assert stored["source_rev"] == SOURCE_REV
    return {pair["name"]: pair for pair in stored["pairs"]}


def _engine_forms() -> dict[str, dict[str, Any]]:
    return {name: pair["engine"] for name, pair in _engine_pairs().items()}


def engine_names() -> tuple[str, ...]:
    """The names of the definitions `engine.json` pairs with an engine form."""
    return tuple(_engine_pairs())


def engine_definition_of(name: str) -> dict[str, Any]:
    """A fresh copy of the definition `name` of `engine.json`: the vector of that
    name, or the definition the pair states itself."""
    pair = _engine_pairs()[name]
    return copy.deepcopy(pair["definition"]) if "definition" in pair else vector(name)


def engine_form(name: str) -> dict[str, Any]:
    """A fresh copy of the engine form dfo-apis expands the definition `name` to."""
    return copy.deepcopy(_engine_forms()[name])
