"""The versions the harness tests' fake mints name.

A fake mint serves one frame file per version. The version is named by the token
of the frame data-mcp parses out of that file (`version_of`).
"""

from __future__ import annotations

from data_mcp.frames import parse
from dfo_frame_grammar import frame_sha256, mint_content_version


def version_of(frame_file: bytes) -> str:
    """The `content_version` of the version whose frame file is `frame_file`: the
    token of the frame data-mcp parses out of it."""
    frame = parse.frame_from_parquet_bytes(frame_file)
    return mint_content_version(frame_sha256=frame_sha256(frame))
