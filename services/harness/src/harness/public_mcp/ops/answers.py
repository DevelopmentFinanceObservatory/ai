"""What a public tool or op answers when one of its ops refuses."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from common.apis.parsers import DEFAULT_RETRY_AFTER_S
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.mcp.refusal import RefusalEnvelope, RetryMode, refusal_meta
from common.mcp.refusal_result import refusal_result
from common.telemetry.uri_redaction import redact_uris
from fastmcp.tools.base import ToolResult

from harness.public_mcp.codes import PublicCode
from harness.public_mcp.ops.executor import OpResult
from harness.public_mcp.ops.refusals import (
    PUBLIC_REFUSALS,
    ChildRefusal,
    public_envelope,
    reason_row,
    retry_sentence,
    stamped,
)

logger = logging.getLogger(__name__)


def public_refusal(
    result: OpResult,
    *,
    name: str,
    argument: str | None = None,
) -> OpResult:
    """`result` with a child's refusal converted to `name`'s, and anything else unchanged.

    A code `name`'s validation was meant to refuse first (`Row.prevalidated`) is logged as a seam
    gap, unless a reason row answers it. Where the public refusal states another code, the child's
    replaces `upstream_code`, which is then only logged.
    """
    child = result.child
    if child is None:
        return result
    row = PUBLIC_REFUSALS.get((child.tool, child.code))
    if row is not None and row.prevalidated and reason_row(child.code, child.reason) is None:
        logger.warning(
            "public seam gap tool=%s code=%s caller=%s%s",
            child.tool,
            child.code,
            name,
            _gap_details(child),
        )
    refusal = public_envelope(child, name=name, argument=argument)
    upstream_code = child.upstream_code
    if refusal["code"] != child.code:
        if upstream_code is not None:
            logger.warning(
                "upstream code %s of %s refusing %s gives way to the child's",
                upstream_code,
                child.tool,
                child.code,
            )
        upstream_code = child.code
    return dataclasses.replace(
        result,
        op=name,
        content=[],
        refusal=refusal,
        child=None,
        child_code=child.code,
        upstream_code=upstream_code,
        meta=None,
        structured_content=None,
    )


# A platform's validation detail quotes the value it refused and then says what was wrong, so a cut
# value keeps its head and its tail.
_LOGGED_CHARS = 4_000


def _gap_details(child: ChildRefusal) -> str:
    """The argument and diagnostics `child` states, for the log, with credentials in URIs redacted."""
    stated = {"argument": child.argument, **child.diagnostics}
    return "".join(
        f" {key}={_clipped(repr(redact_uris(value)))}"
        for key, value in stated.items()
        if value is not None
    )


def _clipped(text: str, *, limit: int = _LOGGED_CHARS) -> str:
    """`text` within `limit` characters, cut in the middle when there is room for a marker."""
    if len(text) <= limit:
        return text
    if limit <= len(f"...[{len(text)} chars cut]..."):
        return text[:limit]
    cut = len(text) - limit
    while True:
        marker = f"...[{cut} chars cut]..."
        kept = limit - len(marker)
        if len(text) - kept == cut:
            break
        cut = len(text) - kept
    head = (kept + 1) // 2
    return f"{text[:head]}{marker}{text[len(text) - (kept - head) :]}"


def refused_op(
    op: str, *, code: PublicCode, retry_mode: RetryMode, message: str, fix: dict[str, Any]
) -> OpResult:
    """The public tool's or op's refusal before or between its child calls."""
    refusal = {"code": code, "retry_mode": retry_mode.value, "message": message, "fix": fix}
    return OpResult(op=op, content=[], refusal=refusal, expansion=(op,))


# The verdicts of a `spec_` frame's record read that refuse before any call.
REFUSING_VERDICTS = frozenset({Verdict.UNKNOWN_RENDERING, Verdict.RETRY})


_SERVICE_WORDS = {"frame-store": "the frame store", "dfo-apis": "the data service"}


def record_refusal(op: str, frame: Mapping[str, str], read: RecordVerdict) -> OpResult:
    """`op`'s refusal over a frame whose mint record read gave `read`, as analysis-mcp's verbs word
    it.

    Raises:
        ValueError: For a verdict that does not refuse.
    """
    pair = {"spec_id": frame["spec_id"], "content_version": frame["content_version"]}
    named = f"{pair['spec_id']}, {pair['content_version']}"
    match read.verdict:
        case Verdict.UNKNOWN_RENDERING:
            return refused_op(
                op,
                code="rendering_not_recorded",
                retry_mode=RetryMode.CORRECT_AND_RETRY,
                message=(
                    f"{op}: The frame {named} was fetched with {', '.join(read.options)}, "
                    "which this call cannot read the frame with. Call get_data for the same "
                    "data without those options and pass the new frame_ref it returns."
                ),
                fix={**pair, "options": list(read.options), "next_step": "get_data"},
            )
        case Verdict.RETRY:
            result = refused_op(
                op,
                code="service_unavailable",
                retry_mode=RetryMode.RETRY_AFTER_DELAY,
                message=(
                    f"{op}: The record of the frame {named} could not be read from "
                    f"{_SERVICE_WORDS.get(read.service or '', 'the service that holds it')} "
                    "just now. "
                    + retry_sentence(RetryMode.RETRY_AFTER_DELAY, DEFAULT_RETRY_AFTER_S)
                ),
                fix={**pair, "service": read.service},
            )
            refusal = {**(result.refusal or {}), "retry_after_s": DEFAULT_RETRY_AFTER_S}
            return dataclasses.replace(result, refusal=refusal)
        case _:
            raise ValueError(f"the verdict {read.verdict} refuses nothing")


def frame_not_held(op: str, frame: Mapping[str, str]) -> OpResult:
    """`op`'s refusal over a pair dfo-apis has no frame under."""
    spec_id, content_version = frame["spec_id"], frame["content_version"]
    return refused_op(
        op,
        code="frame_not_held",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=(
            f"No frame has spec_id {spec_id} and content_version {content_version}. Use a "
            "pair a get_data or run_steps result printed."
        ),
        fix={"spec_id": spec_id, "content_version": content_version, "next_step": "get_data"},
    )


def as_tool_result(result: OpResult, *, tool: str, accepted: Sequence[str]) -> ToolResult:
    """`result` as the public tool `tool` answers it, any refusal converted and stamped."""
    if result.ok:
        structured = result.structured_content
        return ToolResult(
            content=list(result.content),
            structured_content=dict(structured) if structured is not None else None,
            meta=dict(result.meta) if result.meta is not None else None,
        )
    converted = public_refusal(result, name=tool)
    envelope = stamped(converted.refusal or {}, kind="tool", name=tool, accepted=accepted)
    rendered = refusal_result(
        RefusalEnvelope(
            code=envelope["code"],
            retry_mode=RetryMode(envelope["retry_mode"]),
            message=envelope["message"],
            fix=envelope["fix"],
            retry_after_s=envelope.get("retry_after_s"),
        )
    )
    return ToolResult(
        content=rendered.content,
        structured_content=rendered.structured_content,
        meta=refusal_meta(code=envelope["code"], upstream_code=converted.upstream_code),
        is_error=True,
    )
