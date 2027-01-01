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
    """Whether an id a later call needs appears verbatim in the model-facing text."""

    key: str
    value: str
    source: str
    in_text: bool


@dataclass(kw_only=True)
class Call:
    """One tool call of a journey step. `refused` is an `isError` result, `not_run` a step whose
    reference is missing.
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
    """`block` as JSON, its bytes replaced by size and digest so a capture stays readable. `data`
    has the base64 for the caller to write out and drop.
    """
    record = block.model_dump(by_alias=True, mode="json", exclude_none=True)
    if isinstance(block, mt.ImageContent | mt.AudioContent):
        raw = base64.b64decode(block.data)
        record["bytes"] = len(raw)
        record["sha256"] = hashlib.sha256(raw).hexdigest()
    return record
