"""Canonicalisation and verification of the spec1 identity core.

`spec_id = "spec_" + sha256(canonical_bytes).hexdigest()[:32]`, where
`canonical_bytes` is `rfc8785.dumps(identity)` -- RFC 8785 (JSON
Canonicalization Scheme) applied to the identity document apis serialises
under `Spec.definition.identity`. This module owns no knowledge of that
document's shape beyond treating it as an opaque JSON-compatible mapping:
`dfo-spec-kit` mints and verifies spec_ids the same way internally, but is
not a dependency here -- `rfc8785` and `hashlib` are enough to check that a
document reproduces the id it claims.

That holds for identity version 1, whose documents state
`"identity_version": "spec1"` or no version at all. A version 2 document
states `"identity_version": 2` and is hashed by apis under rules this service
does not hold, so its spec_id is taken as apis issued it after a grammar check
(`identity_version`, `verify_write`).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import rfc8785

_SPEC_ID_PREFIX = "spec_"
_DIGEST_HEX_LENGTH = 32
_SPEC_ID_GRAMMAR = re.compile(r"spec_[0-9a-f]{32}")


class IdentityMismatch(Exception):  # noqa: N818 -- named for the refusal it maps to, not a generic "Error"
    """Raised when an identity document does not hash to its claimed spec_id.

    Deterministic: the same identity document reproduces the same mismatch
    every time, so a caller must refuse rather than retry unmodified.
    """

    def __init__(self, *, expected_spec_id: str, actual_spec_id: str) -> None:
        self.expected_spec_id = expected_spec_id
        self.actual_spec_id = actual_spec_id
        super().__init__(
            f"identity does not reproduce spec_id: expected {expected_spec_id!r}, "
            f"got {actual_spec_id!r}"
        )


class MalformedSpecId(IdentityMismatch):
    """Raised when a version 2 identity claims a spec_id outside `spec_` plus 32 lowercase hex.

    A version 2 spec_id is not recomputed here, so the grammar is the whole of
    the check, and a caller refuses it as it refuses any `IdentityMismatch`.
    """

    def __init__(self, *, expected_spec_id: str) -> None:
        super().__init__(expected_spec_id=expected_spec_id, actual_spec_id="")
        self.args = (f"a version 2 identity claims a malformed spec_id: {expected_spec_id!r}",)


@dataclass(frozen=True, kw_only=True)
class StoredDefinition:
    """One checked definition, keyed by `spec_id` and `schema_version`.

    `canonical_bytes` is the RFC 8785 canonical JSON of its identity document. The wire
    sidecar `{schema_version, spec_id, identity}` a caller hands back is reconstructed from
    these three fields.
    """

    spec_id: str
    schema_version: int
    canonical_bytes: bytes


def identity_version(identity: Mapping[str, Any]) -> Literal[1, 2]:
    """The identity version `identity` states: 2 for `"identity_version": 2`, else 1.

    Version 1 documents state `"spec1"` or carry no member. Any other value
    stays on the version 1 path, which hashes it as before.
    """
    version = identity.get("identity_version")
    return 2 if type(version) is int and version == 2 else 1


def canonicalize(identity: dict[str, Any]) -> bytes:
    """Return the RFC 8785 canonical JSON bytes of `identity`."""
    return rfc8785.dumps(identity)


def spec_id_for(canonical_bytes: bytes) -> str:
    """Derive the spec_id from already-canonicalised bytes."""
    return _SPEC_ID_PREFIX + hashlib.sha256(canonical_bytes).hexdigest()[:_DIGEST_HEX_LENGTH]


def verify_write(identity: dict[str, Any], expected_spec_id: str) -> bytes:
    """Canonicalise `identity` and verify it reproduces `expected_spec_id`.

    Returns the canonical bytes on success. Raises
    `IdentityMismatch` when the canonicalised identity does not reproduce the
    envelope's own spec_id. A version 2 identity keeps the spec_id apis issued
    and raises `MalformedSpecId` only when that id breaks the grammar.
    """
    canonical_bytes = canonicalize(identity)
    if identity_version(identity) == 2:
        _check_grammar(expected_spec_id)
        return canonical_bytes
    actual_spec_id = spec_id_for(canonical_bytes)
    if actual_spec_id != expected_spec_id:
        raise IdentityMismatch(expected_spec_id=expected_spec_id, actual_spec_id=actual_spec_id)
    return canonical_bytes


def _check_grammar(spec_id: str) -> None:
    if not _SPEC_ID_GRAMMAR.fullmatch(spec_id):
        raise MalformedSpecId(expected_spec_id=spec_id)
