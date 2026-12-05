"""Canonical JSON bytes (RFC 8785) and their SHA-256 digest.

Plan revisions, program and requirement digests and resolved-state keys are
persisted, so every one of them is computed here and cannot drift apart.
"""

from __future__ import annotations

import hashlib
from typing import Any, cast

import rfc8785


def canonical_bytes(content: object) -> bytes:
    """`content` as RFC 8785 canonical JSON.

    Raises `rfc8785.CanonicalizationError` for a value RFC 8785 cannot encode.
    """
    # rfc8785 types its argument as its own JSON union; it refuses anything else at run time.
    return rfc8785.dumps(cast("Any", content))


def canonical_digest(content: object) -> str:
    """Lowercase SHA-256 hex of `canonical_bytes(content)`."""
    return hashlib.sha256(canonical_bytes(content)).hexdigest()
