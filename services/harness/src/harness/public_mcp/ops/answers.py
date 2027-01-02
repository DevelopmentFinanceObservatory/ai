"""What a public tool or op answers when one of its ops refuses.

A public tool or op answers a child's refusal with one it builds from that value
(`public_refusal`), in `/mcp`'s terms (`harness.public_mcp.ops.refusals`). The tool's
boundary (`as_tool_result`) converts a refusal no handler converted, names the tool and
its arguments in `fix` (`harness.public_mcp.ops.refusals.stamped`), and renders the one
text block, the envelope and the `_meta` a caller reads. An op refuses on its own
before or between its child calls with `refused_op`, over a `spec_` frame whose
mint record read refuses with `record_refusal`, and over a pair dfo-apis holds no frame
under with `frame_not_held`.
"""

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
    sent: Mapping[str, str] | None = None,
) -> OpResult:
    """`result` as the public tool or op `name` answers it: a success, or a refusal
    already converted, unchanged, and a child's refusal as `name`'s own
    (`harness.public_mcp.ops.refusals.public_envelope`), with `argument`, the caller's
    argument it concerns, when given, and `sent`, the keys of the payload `name` sent the
    child that the caller's arguments set, with the argument that set each, when known.
    A code whose row the public tool's validation was meant to refuse first
    (`Row.prevalidated`), and whose child states no reason `REASON_ROWS` answers, is logged
    as a public seam gap, with the argument and the
    diagnostics (`ChildRefusal.diagnostics`) the child states.

    The child's own code stays in `OpResult.child_code`. Where the public refusal states
    another, it is the `upstream_code` too, in place of the one the child states, which
    is logged."""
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
    refusal = public_envelope(child, name=name, argument=argument, sent=sent)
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


# The most characters of each value a seam gap's log line carries, quoted. A platform's
# structural-validation detail quotes the value it refused, then says what was wrong
# with it, so a cut value keeps its head and its tail.
_LOGGED_CHARS = 4_000


def _gap_details(child: ChildRefusal) -> str:
    """The argument and diagnostics `child` states, as the tail of a seam gap's log line,
    each with the credentials in its URIs cut out (`common.telemetry.uri_redaction.redact_uris`),
    then quoted and cut to `_LOGGED_CHARS` (`_clipped`); empty when it states none."""
    stated = {"argument": child.argument, **child.diagnostics}
    return "".join(
        f" {key}={_clipped(repr(redact_uris(value)))}"
        for key, value in stated.items()
        if value is not None
    )


def _clipped(text: str, *, limit: int = _LOGGED_CHARS) -> str:
    """`text` within `limit` characters: whole when it fits, else its head and its tail
    around a marker counting the characters cut, or its head alone when `limit` leaves no
    room beside the marker."""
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
    """An `OpResult` refusing `op` with `code`: the public tool's or op's own refusal,
    before or between its child calls. Its `expansion` is `(op,)`, as a child's
    refusal's is."""
    refusal = {"code": code, "retry_mode": retry_mode.value, "message": message, "fix": fix}
    return OpResult(op=op, content=[], refusal=refusal, expansion=(op,))


# The verdicts of a `spec_` frame's record read that refuse before any call
# (`record_refusal`); every other verdict lets the call go on.
REFUSING_VERDICTS = frozenset(
    {Verdict.UNKNOWN_RENDERING, Verdict.RETRY, Verdict.GONE, Verdict.REVOKED}
)


# The services a frame's record is read from, in words.
_SERVICE_WORDS = {"frame-store": "the frame store", "dfo-apis": "the data service"}


def record_refusal(op: str, frame: Mapping[str, str], read: RecordVerdict) -> OpResult:
    """`op`'s refusal over the `spec_` frame `frame` whose mint record read gave `read`,
    a verdict that refuses before any call (`REFUSING_VERDICTS`), with
    the code and retry mode analysis-mcp's verbs give it: `service_unavailable` after a
    delay, `rendering_not_recorded` with the record's `options`, `frame_expired` or
    `snapshot_revoked`, the last three with `next_step` naming `get_data`, a key
    `refusals.stamped` keeps. The macros and `chart` both refuse with it.

    Raises:
        ValueError: For a verdict that does not refuse.
    """
    pair = {"spec_id": frame["spec_id"], "content_version": frame["content_version"]}
    named = f"{pair['spec_id']}, {pair['content_version']}"
    fetch_again = "Call get_data for the same data and pass the new frame_ref it returns."
    fix: dict[str, Any] = {**pair, "next_step": "get_data"}
    match read.verdict:
        case Verdict.UNKNOWN_RENDERING:
            code, message = (
                "rendering_not_recorded",
                f"The frame {named} was fetched with {', '.join(read.options)}, which this "
                "call cannot read the frame with.",
            )
            fetch_again = (
                "Call get_data for the same data without those options and pass the new "
                "frame_ref it returns."
            )
            fix = {**pair, "options": list(read.options), "next_step": "get_data"}
        case Verdict.GONE:
            code, message = (
                "frame_expired",
                f"The file the frame {named} was read from aged out or was replaced.",
            )
        case Verdict.REVOKED:
            code, message = "snapshot_revoked", f"The data behind the frame {named} was taken down."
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
    return refused_op(
        op,
        code=code,
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message=f"{op}: {message} {fetch_again}",
        fix=fix,
    )


def frame_not_held(op: str, frame: Mapping[str, str]) -> OpResult:
    """`op`'s refusal over the frame `frame` names when dfo-apis holds no frame under
    its pair (`harness.public_mcp.tools.steps.run.FrameNotHeld`): `frame_not_held`, with
    the pair and `next_step` naming `get_data`, a key `refusals.stamped` keeps."""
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
    """`result` as the public tool `tool`, taking `accepted`, answers: a success's
    content, structured content and `_meta`; a refusal converted (`public_refusal`),
    stamped with `tool` and `accepted` (`harness.public_mcp.ops.refusals.stamped`), and
    rendered as one text block and its envelope, with `_meta` stating the code and the
    `upstream_code` alone."""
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
