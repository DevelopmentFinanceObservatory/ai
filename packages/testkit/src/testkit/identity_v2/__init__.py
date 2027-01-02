"""Version 2 identities for tests, taken from the dfo-apis contract.

The JSON files beside this module are copies of dfo-apis' `contract/identity-v2/` at `SOURCE_REV`,
except `engine.json`, which pairs definitions with the engine form dfo-apis' `engine_definition`
expands them to. `edited` refuses an edit the schema does not admit, so an identity in a test is one
apis could have issued.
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
SOURCE_REV = "30c303c090999f5473d476f6f96a24d81041bc33"

_HERE = Path(__file__).parent


@cache
def _schema(name: str) -> dict[str, Any]:
    return json.loads((_HERE / name).read_text())


@cache
def _vectors() -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in json.loads((_HERE / "vectors.json").read_text())}


def vector_names() -> tuple[str, ...]:
    return tuple(_vectors())


def vector(name: str) -> dict[str, Any]:
    return copy.deepcopy(_vectors()[name]["definition"])


def vector_spec_id(name: str) -> str:
    return _vectors()[name]["id"]


def validate(identity: Any) -> None:
    """Check `identity` against the derived schema when it states `steps`, else the definition
    schema. Raises `jsonschema.ValidationError`.
    """
    derived = isinstance(identity, dict) and "steps" in identity
    schema = _schema("derived.schema.json" if derived else "definition.schema.json")
    jsonschema.validate(identity, schema, cls=jsonschema.Draft202012Validator)


def edited(name: str, **members: Any) -> dict[str, Any]:
    """The contract vector `name` with `members` replaced. Raises `jsonschema.ValidationError` if
    the schema does not admit the result.
    """
    identity = {**vector(name), **members}
    validate(identity)
    return identity


def made(**members: Any) -> dict[str, Any]:
    """The contract vector `no-family` with `members` replaced. Its `window` stays only where
    `members` states one.
    """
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
    return tuple(_engine_pairs())


def engine_definition_of(name: str) -> dict[str, Any]:
    pair = _engine_pairs()[name]
    return copy.deepcopy(pair["definition"]) if "definition" in pair else vector(name)


def engine_form(name: str) -> dict[str, Any]:
    return copy.deepcopy(_engine_forms()[name])
