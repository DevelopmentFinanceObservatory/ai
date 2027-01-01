"""Checking the definition a caller hands in, and editing a version 1 identity. Only apis can edit a
version 2 identity, since it hashes those under rules this service does not have.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import rfc8785
from common.apis.identity_view import same_window, with_window

from data_mcp.definitions.identity import (
    StoredDefinition,
    canonicalize,
    identity_version,
    spec_id_for,
    verify_write,
)

# Must match what `data_mcp.definitions.identity.spec_id_for` mints.
SPEC_ID_PATTERN = r"^spec_[0-9a-f]{32}$"

# The cap of apis' registry in bytes of compact UTF-8 JSON
# (`spec_registry.identity._MAX_IDENTITY_DOCUMENT_BYTES`). A larger identity could never be minted.
MAX_IDENTITY_BYTES = 65_536


def identity_definition(definition: Mapping[str, Any]) -> StoredDefinition:
    """Raises `IdentityMismatch` when the identity does not hash to the spec_id."""
    spec_id = definition["spec_id"]
    return StoredDefinition(
        spec_id=spec_id,
        schema_version=definition["schema_version"],
        canonical_bytes=verify_write(definition.get("identity") or {}, spec_id),
    )


def stored_definition(node: Mapping[str, Any]) -> StoredDefinition | None:
    """`None` when the Search API Spec block has no `definition`, or one with no `spec_id`. Raises
    `IdentityMismatch` when the identity does not hash to its spec_id.
    """
    definition = node.get("definition")
    if not definition or not definition.get("spec_id"):
        return None
    return identity_definition(definition)


class IdentityUnusable(ValueError):  # noqa: N818 -- named for what it says of the identity, as `IdentityMismatch` is
    """An identity past `MAX_IDENTITY_BYTES`, or not representable as RFC 8785 JSON (an integer past
    2**53, say), so no spec_id can be computed for it.
    """


class EditNeedsServer(IdentityUnusable):
    """An edit of a version 2 identity, whose spec_id only apis can compute."""

    def __init__(self) -> None:
        super().__init__("an edit of a version 2 identity needs Search to issue its spec_id")


def edited_spec_id(edited: Mapping[str, Any]) -> str:
    """Every local edit of an identity takes its spec_id here. Raises `EditNeedsServer` for a
    version 2 identity.
    """
    if identity_version(edited) == 2:
        raise EditNeedsServer
    return spec_id_for(canonicalize(dict(edited)))


def caller_definition(definition: Mapping[str, Any]) -> StoredDefinition:
    """A `{schema_version, spec_id, identity}` sidecar this service did not read from the Search
    API, such as a Studio seed's, checked as apis' registry checks it.

    Raises:
        IdentityUnusable: If the identity is past the cap or has no RFC 8785 form.
        IdentityMismatch: If the identity does not hash to the spec_id.
        KeyError: If the sidecar has no `spec_id`.
    """
    identity = definition.get("identity") or {}
    size = len(json.dumps(identity, separators=(",", ":"), ensure_ascii=False).encode())
    if size > MAX_IDENTITY_BYTES:
        raise IdentityUnusable(
            f"the identity is {size:,} bytes, past the {MAX_IDENTITY_BYTES:,}-byte cap"
        )
    try:
        return identity_definition(definition)
    except rfc8785.CanonicalizationError as exc:
        raise IdentityUnusable(f"the identity has no canonical JSON form: {exc}") from exc


def windowed_identity(
    identity: Mapping[str, Any], window: Mapping[str, Any]
) -> tuple[str, dict[str, Any]]:
    """`identity` over `window`, and the spec_id that hashes from it.

    `window` replaces `requested_window` whole and must be in the identity's form. That is all apis
    does for `get_data`'s `scope.window` (`datasets_api.surgery.apply_scope_surgery`), and both
    sides hash the same RFC 8785 bytes, so the spec_id is the one apis answers under.

    Raises:
        WindowEditNeedsServer: If `identity` is a version 2 identity.
    """
    copy = edit_of(with_window(identity, window))
    return copy.spec_id, copy.identity


def unit_identity(
    identity: Mapping[str, Any], unit: Mapping[str, Any]
) -> tuple[str, dict[str, Any]]:
    """`identity` stating `unit` as its unit, and the spec_id that hashes from it.

    `unit` replaces `facets.unit` whole and must be in the identity core's normal form
    (`search.models.identity` in dfo-apis): `base_year` is present exactly when prices are constant,
    and `currency` is the upper-case ISO 4217 code.

    Raises:
        ValueError: If `unit` is not in that form.
        EditNeedsServer: If `identity` is a version 2 identity.
    """
    currency, prices, base_year = unit.get("currency"), unit.get("prices"), unit.get("base_year")
    if not isinstance(currency, str) or currency != currency.upper() or not currency:
        raise ValueError(f"a unit's currency is an upper-case ISO 4217 code, not {currency!r}")
    request: dict[str, Any] = {"currency": currency, "prices": prices}
    if prices == "constant":
        if not isinstance(base_year, int) or isinstance(base_year, bool):
            raise ValueError("a constant-price unit states an integer base_year")
        request["base_year"] = base_year
    elif prices == "current":
        if base_year is not None:
            raise ValueError("a current-price unit states no base_year")
    else:
        raise ValueError(f"a unit's prices are 'current' or 'constant', not {prices!r}")
    facets = {
        **(identity.get("facets") or {}),
        "unit": {"state": "value", "request": request},
    }
    edited = {**identity, "facets": facets}
    return edited_spec_id(edited), edited


@dataclass(frozen=True)
class Same:
    """The identity already states the window, so the caller keeps its spec_id."""


@dataclass(frozen=True, kw_only=True)
class Copy:
    """`identity` over the window, and the `spec_id` it hashes to."""

    spec_id: str
    identity: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class NeedsServer:
    """A window edit of a version 2 identity, whose spec_id only apis can compute."""

    identity: dict[str, Any]


type WindowEdit = Same | Copy

WINDOW_EDIT_NEEDS_SERVER = "window_edit_needs_server"


class WindowEditNeedsServer(ValueError):  # noqa: N818 -- named for its code, `window_edit_needs_server`
    """A window edit of a version 2 identity."""

    code = WINDOW_EDIT_NEEDS_SERVER

    def __init__(self, edit: NeedsServer) -> None:
        super().__init__(
            "the window of a version 2 identity can only be changed by Search, which issues "
            "its spec_id"
        )
        self.edit = edit


def edit_of(edited: Mapping[str, Any]) -> Copy:
    """Raises `WindowEditNeedsServer` when `edited` is a version 2 identity."""
    if identity_version(edited) == 2:
        return unapplied_window(NeedsServer(identity=dict(edited)))
    return Copy(spec_id=edited_spec_id(edited), identity=dict(edited))


def window_edit(identity: Mapping[str, Any], window: Mapping[str, Any]) -> Same | Copy:
    """`window` is in the version 1 form. Raises `WindowEditNeedsServer` when `identity` is a
    version 2 identity not over `window`.
    """
    if same_window(identity, window):
        return Same()
    return edit_of(with_window(identity, window))


def unapplied_window(edit: NeedsServer) -> Copy:
    """Always raises `WindowEditNeedsServer`, so no caller goes on with the identity's window in
    place of the one asked for.
    """
    raise WindowEditNeedsServer(edit)
