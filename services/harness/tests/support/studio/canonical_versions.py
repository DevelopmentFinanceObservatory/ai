from __future__ import annotations

from data_mcp.frames import parse
from dfo_frame_grammar import frame_sha256, mint_content_version


def version_of(frame_file: bytes) -> str:
    frame = parse.frame_from_parquet_bytes(frame_file)
    return mint_content_version(frame_sha256=frame_sha256(frame))
