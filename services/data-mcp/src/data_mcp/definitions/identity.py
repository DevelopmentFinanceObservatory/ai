"""Canonicalisation and verification of spec_ids.

A version 1 spec_id is a hash of the identity's RFC 8785 JSON. A version 2 identity is hashed by
apis under rules this service does not have, so its spec_id is taken as apis issued it after a
grammar check.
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
    """An identity document does not hash to its claimed spec_id. The mismatch is deterministic, so
    a caller must refuse rather than retry.
    """

    def __init__(self, *, expected_spec_id: str, actual_spec_id: str) -> None:
        self.expected_spec_id = expected_spec_id
        self.actual_spec_id = actual_spec_id
        super().__init__(
            f"identity does not reproduce spec_id: expected {expected_spec_id!r}, "
            f"got {actual_spec_id!r}"
        )


class MalformedSpecId(IdentityMismatch):
    """A version 2 identity claims a spec_id outside `spec_` plus 32 lowercase hex."""

    def __init__(self, *, expected_spec_id: str) -> None:
        super().__init__(expected_spec_id=expected_spec_id, actual_spec_id="")
        self.args = (f"a version 2 identity claims a malformed spec_id: {expected_spec_id!r}",)


@dataclass(frozen=True, kw_only=True)
class StoredDefinition:
    """One checked definition. `canonical_bytes` is the RFC 8785 JSON of its identity document."""

    spec_id: str
    schema_version: int
    canonical_bytes: bytes


def identity_version(identity: Mapping[str, Any]) -> Literal[1, 2]:
    """Version 1 documents state `"spec1"` or nothing. Any other value is hashed as version 1."""
    version = identity.get("identity_version")
    return 2 if type(version) is int and version == 2 else 1


def canonicalize(identity: dict[str, Any]) -> bytes:
    return rfc8785.dumps(identity)


def spec_id_for(canonical_bytes: bytes) -> str:
    return _SPEC_ID_PREFIX + hashlib.sha256(canonical_bytes).hexdigest()[:_DIGEST_HEX_LENGTH]


def verify_write(identity: dict[str, Any], expected_spec_id: str) -> bytes:
    """The canonical bytes of `identity`. Raises `IdentityMismatch` when they do not reproduce
    `expected_spec_id`, and for a version 2 identity `MalformedSpecId` when the id breaks the
    grammar.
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
