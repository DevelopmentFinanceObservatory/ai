"""Digests and content versions of the Parquet bytes a test's transport serves."""

from __future__ import annotations

import hashlib

from common.materialisation.frame_codec import frame_from_verified_parquet_bytes
from dfo_frame_grammar import frame_sha256, mint_content_version


def digest_of(data: bytes) -> str:
    """The `sha256:<hex>` artifact digest a mint advertises for exactly `data`."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def content_version_of(data: bytes) -> str:
    """The `content_version` apis mints for the canonical frame `data` holds."""
    return mint_content_version(frame_sha256=frame_sha256(frame_from_verified_parquet_bytes(data)))
