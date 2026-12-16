"""Version 2 identities for tests, taken from the dfo-apis contract.

`definition.schema.json`, `derived.schema.json` and `vectors.json` are copies of the
files of those names in dfo-apis `contract/identity-v2/` at `SOURCE_REV`. A test builds
a version 2 identity from a vector (`vector`) and edits it through `edited`, which
refuses an edit the schema does not admit, so a version 2 identity in a test is one
apis could have issued.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path
from typing import Any

import jsonschema

# The dfo-apis revision the three files are copied from.
SOURCE_REV = "ae45ed77fe4ef453d89836e45c35c0f4c1e0134b"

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
