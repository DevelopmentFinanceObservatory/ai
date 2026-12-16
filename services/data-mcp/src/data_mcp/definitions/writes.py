"""Writing spec definitions from Search results into the definition store.

`search` and `resolve_definition` register every definition their own
envelope carries (`stored_definition`, `put_definitions`). Every write is
verified first: an identity must hash to the spec_id it is stored under, so
a write can only ever add the definition its spec_id names.
`caller_definition` checks a definition this service did not read from
Search itself, as the apis service's registry takes it, and `windowed_identity`
computes an identity over other years and `unit_identity` one in another unit, each with
the spec_id it hashes to (`edited_spec_id`). An edit of a version 2 identity raises
`EditNeedsServer`: apis hashes those under rules this service does not hold.

`window_edit` is the window edit a caller acts on, as a closed result: `Same` or `Copy`.
The edit of a version 2 identity is a `NeedsServer`, which only this module builds and
whose one handler is `unapplied_window`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import rfc8785
from common.apis.identity_window import identity_window, with_window
from fastmcp.tools import ToolResult

from data_mcp.definitions.holder import get_store
from data_mcp.definitions.identity import (
    canonicalize,
    identity_version,
    spec_id_for,
    verify_write,
)
from data_mcp.definitions.protocol import DefinitionStoreUnavailable, StoredDefinition
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result

# A definition-store write failure carries no `UpstreamError` to compute a
# wait from, so a fixed floor stands in for one.
_DEFINITION_STORE_RETRY_AFTER_S = 5.0
_DEFINITION_STORE_SERVICE_NAME = "the definition store"

# "spec_" and the 32 lowercase hex characters
# `data_mcp.definitions.identity.spec_id_for` mints.
SPEC_ID_PATTERN = r"^spec_[0-9a-f]{32}$"

# The largest identity the apis service's registry takes, in bytes of compact UTF-8
# JSON (`spec_registry.identity._MAX_IDENTITY_DOCUMENT_BYTES`): a larger one
# could never be minted, so it is not stored either.
MAX_IDENTITY_BYTES = 65_536


def identity_definition(definition: Mapping[str, Any]) -> StoredDefinition:
    """A `{schema_version, spec_id, identity}` sidecar as a stored definition.

    Raises:
        IdentityMismatch: If the identity does not hash to the spec_id.
    """
    spec_id = definition["spec_id"]
    return StoredDefinition(
        spec_id=spec_id,
        schema_version=definition["schema_version"],
        canonical_bytes=verify_write(definition.get("identity") or {}, spec_id),
    )


def stored_definition(node: Mapping[str, Any]) -> StoredDefinition | None:
    """The verified definition a Search API Spec block carries, or `None` when it carries none.

    A block with no `definition`, or a `definition` with no `spec_id`, carries
    none.

    Raises:
        IdentityMismatch: If the definition's identity does not hash to its spec_id.
    """
    definition = node.get("definition")
    if not definition or not definition.get("spec_id"):
        return None
    return identity_definition(definition)


async def put_definitions(definitions: Sequence[StoredDefinition]) -> ToolResult | None:
    """Write `definitions`, returning a refusal when the store is unreachable and `None` otherwise."""
    if not definitions:
        return None
    try:
        await get_store().put_many(definitions)
    except DefinitionStoreUnavailable:
        return to_tool_result(
            ToolRefusal.service_unavailable(
                service=_DEFINITION_STORE_SERVICE_NAME,
                retry_after_s=_DEFINITION_STORE_RETRY_AFTER_S,
            )
        )
    return None


class IdentityUnusable(ValueError):  # noqa: N818 -- named for what it says of the identity, as `IdentityMismatch` is
    """An identity this service will not store: past `MAX_IDENTITY_BYTES`, or not
    representable as RFC 8785 JSON (an integer past 2**53, say), so no spec_id can
    be computed for it."""


class EditNeedsServer(IdentityUnusable):
    """An edit of a version 2 identity, whose spec_id only apis can compute.

    A caller refuses it as it refuses any `IdentityUnusable`. The edit is
    apis's to make, under the identity rules it holds.
    """

    def __init__(self) -> None:
        super().__init__("an edit of a version 2 identity needs Search to issue its spec_id")


def edited_spec_id(edited: Mapping[str, Any]) -> str:
    """The spec_id an edited identity hashes to, for a version 1 identity.

    Every local edit of an identity (`windowed_identity`, `unit_identity`, and
    the edits `harness.cards.units` makes) takes its spec_id here.

    Raises:
        EditNeedsServer: If `edited` is a version 2 identity.
    """
    if identity_version(edited) == 2:
        raise EditNeedsServer
    return spec_id_for(canonicalize(dict(edited)))


def caller_definition(definition: Mapping[str, Any]) -> StoredDefinition:
    """A `{schema_version, spec_id, identity}` sidecar a caller handed in, checked as the apis service's registry takes it.

    For a definition this service did not read from the Search API itself,
    such as a Studio seed's. The identity's compact JSON is at most
    `MAX_IDENTITY_BYTES`, measured as the apis service's `spec_registry.identity`
    measures it, and it hashes to its spec_id (`identity_definition`).

    Raises:
        IdentityUnusable: If the identity is past the cap or has no RFC 8785 form.
        IdentityMismatch: If the identity does not hash to the spec_id.
        KeyError: If the sidecar carries no `spec_id`.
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
    """`identity` over `window` in place of its own years, and the spec_id that hashes from it.

    `window` replaces `requested_window` whole, in the identity's own form
    (`{"kind": "range", "start_year": 2024, "end_year": 2024}`). That is the
    whole of the scope surgery apis runs for `get_data`'s `scope.window`
    (`datasets_api.surgery.apply_scope_surgery`), and spec_ids hash the same
    RFC 8785 bytes on both sides, so the spec_id is the one that mint answers
    under; `tests/definitions/test_writes.py` pins that against recorded dev
    answers. A served identity is already in the identity core's normal form,
    and a range window of two whole years is too, so hashing it as it stands
    is hashing what apis hashes. The edit of a version 2 identity goes to its one
    handler, `unapplied_window`.

    Raises:
        WindowEditNeedsServer: If `identity` is a version 2 identity.
    """
    copy = edit_of(with_window(identity, window))
    return copy.spec_id, copy.identity


def unit_identity(
    identity: Mapping[str, Any], unit: Mapping[str, Any]
) -> tuple[str, dict[str, Any]]:
    """`identity` stating `unit` as its unit, and the spec_id that hashes from it.

    `unit` is the request of a `value` unit binding,
    `{"currency": "EUR", "prices": "constant", "base_year": 2024}`, which replaces `facets.unit`
    whole (`facets` is created when the identity has none, and its other
    facets stay). The result is in the identity core's normal form
    (`search.models.identity` in dfo-apis): a binding holds exactly one of
    `request` and `ref`, `base_year` is an integer present exactly when
    prices are constant, and `currency` is the upper-case ISO 4217 code.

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
    """A window edit that changes nothing: the identity already states the window, so the
    caller keeps the spec_id it holds."""


@dataclass(frozen=True, kw_only=True)
class Copy:
    """A window edit this service made: `identity` over the window, and the `spec_id` it
    hashes to (`edited_spec_id`)."""

    spec_id: str
    identity: dict[str, Any]


@dataclass(frozen=True, kw_only=True)
class NeedsServer:
    """A window edit of a version 2 identity: `identity` is the edited identity, whose
    spec_id only apis can compute. `unapplied_window` is its one handler."""

    identity: dict[str, Any]


type WindowEdit = Same | Copy

# The code a window edit `unapplied_window` cannot make refuses with.
WINDOW_EDIT_NEEDS_SERVER = "window_edit_needs_server"


class WindowEditNeedsServer(ValueError):  # noqa: N818 -- named for its code, `window_edit_needs_server`
    """A window edit of a version 2 identity, refused by `unapplied_window`. `code` is
    `WINDOW_EDIT_NEEDS_SERVER` and `edit` the edit refused."""

    code = WINDOW_EDIT_NEEDS_SERVER

    def __init__(self, edit: NeedsServer) -> None:
        super().__init__(
            "the window of a version 2 identity can only be changed by Search, which issues "
            "its spec_id"
        )
        self.edit = edit


def edit_of(edited: Mapping[str, Any]) -> Copy:
    """The edit that ends in `edited`, an identity whose window a caller changed: a `Copy`
    under the spec_id it hashes to. The edit of a version 2 identity goes to its one
    handler, `unapplied_window`.

    Raises:
        WindowEditNeedsServer: If `edited` is a version 2 identity.
    """
    if identity_version(edited) == 2:
        return unapplied_window(NeedsServer(identity=dict(edited)))
    return Copy(spec_id=edited_spec_id(edited), identity=dict(edited))


def window_edit(identity: Mapping[str, Any], window: Mapping[str, Any]) -> Same | Copy:
    """`identity` over `window`, a window of the version 1 form, in place of its own years
    (`common.apis.identity_window`): `Same` when it already asks for `window`, else
    `edit_of` the edited identity.

    Raises:
        WindowEditNeedsServer: If `identity` is a version 2 identity not over `window`.
    """
    if identity_window(identity) == dict(window):
        return Same()
    return edit_of(with_window(identity, window))


def unapplied_window(edit: NeedsServer) -> Copy:
    """The one handler of a `NeedsServer` window edit. It refuses, so the plan, discovery
    or read that asked for the edit stops, and no caller goes on with the identity's own
    window.

    Raises:
        WindowEditNeedsServer: Always.
    """
    raise WindowEditNeedsServer(edit)
