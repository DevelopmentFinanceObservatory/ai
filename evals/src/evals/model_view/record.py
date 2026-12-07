"""One recorded tool call, as the server sent it."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

from mcp import types as mt

type Status = Literal["ok", "refused", "protocol_error", "not_run"]


@dataclass(kw_only=True)
class IdCheck:
    """Whether an id a later call needs appears verbatim in the model-facing text.

    Attributes:
        key: The handle's name, such as `spec_id`.
        value: The id.
        source: Where the instrument read it: `meta`, `structured` or `text`.
        in_text: Whether the id appears in the content's text blocks.
    """

    key: str
    value: str
    source: str
    in_text: bool


@dataclass(kw_only=True)
class Call:
    """One tool call of a journey step under one client profile.

    Attributes:
        journey: The journey's name.
        step: The step's id.
        profile: The client profile the call went out under.
        tool: The tool called.
        args: The arguments sent, with every reference resolved.
        note: The journey file's note on the step, if any.
        status: `ok`, `refused` (`isError`), `protocol_error` (a JSON-RPC error),
            or `not_run` (a reference the step needs is missing).
        error: The JSON-RPC error, or the missing reference, for those statuses.
        content: Each content block in order (`block_record`).
        structured_content: The result's `structuredContent`.
        meta: The result's `_meta`.
        elapsed_ms: The call's wall time.
        handles: The ids extracted for later steps (`extract.handles`).
        handle_sources: Where each handle was read from.
        id_checks: The id-in-text check for each id a later call must copy.
    """

    journey: str
    step: str
    profile: str
    tool: str
    args: dict[str, Any]
    note: str | None = None
    status: Status = "ok"
    error: str | None = None
    content: list[dict[str, Any]] = field(default_factory=list)
    structured_content: Any = None
    meta: dict[str, Any] | None = None
    elapsed_ms: int = 0
    handles: dict[str, Any] = field(default_factory=dict)
    handle_sources: dict[str, str] = field(default_factory=dict)
    id_checks: list[IdCheck] = field(default_factory=list)


def block_record(block: mt.ContentBlock) -> dict[str, Any]:
    """`block` as JSON, with image and audio bytes replaced by their size and digest
    (`bytes`, `sha256`) so a capture stays readable; `data` holds the base64 for
    the caller to write out and drop."""
    record = block.model_dump(by_alias=True, mode="json", exclude_none=True)
    if isinstance(block, mt.ImageContent | mt.AudioContent):
        raw = base64.b64decode(block.data)
        record["bytes"] = len(raw)
        record["sha256"] = hashlib.sha256(raw).hexdigest()
    return record
