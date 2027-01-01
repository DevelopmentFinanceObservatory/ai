"""Canonical JSON bytes (RFC 8785) and their SHA-256 digest.

The digests made here are persisted, so they are all computed here and cannot drift apart.
"""

from __future__ import annotations

import hashlib
from typing import Any, cast

import rfc8785


def canonical_bytes(content: object) -> bytes:
    """Raises `rfc8785.CanonicalizationError` for a value RFC 8785 cannot encode."""
    # rfc8785 types its argument as its JSON union and refuses anything else at run time.
    return rfc8785.dumps(cast("Any", content))


def canonical_digest(content: object) -> str:
    return hashlib.sha256(canonical_bytes(content)).hexdigest()
