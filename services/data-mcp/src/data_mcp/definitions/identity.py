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
(`identity_version`, `verify_write`, `verify_read`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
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

    Returns the canonical bytes on success, ready to store. Raises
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


def verify_read(canonical_bytes: bytes, expected_spec_id: str) -> None:
    """Verify bytes read back from storage still hash to `expected_spec_id`.

    A bare hash, no re-canonicalisation: the bytes were already canonical
    when `verify_write` stored them. Raises `IdentityMismatch` on a mismatch;
    the caller must refuse rather than serve the tampered value. Bytes that
    hash to another id but decode to a version 2 identity pass after the
    grammar check, as `verify_write` stored them.
    """
    actual_spec_id = spec_id_for(canonical_bytes)
    if actual_spec_id == expected_spec_id:
        return
    if _is_version_2(canonical_bytes):
        _check_grammar(expected_spec_id)
        return
    raise IdentityMismatch(expected_spec_id=expected_spec_id, actual_spec_id=actual_spec_id)


def _is_version_2(canonical_bytes: bytes) -> bool:
    try:
        document = json.loads(canonical_bytes)
    except ValueError:
        return False
    return isinstance(document, dict) and identity_version(document) == 2


def _check_grammar(spec_id: str) -> None:
    if not _SPEC_ID_GRAMMAR.fullmatch(spec_id):
        raise MalformedSpecId(expected_spec_id=spec_id)
