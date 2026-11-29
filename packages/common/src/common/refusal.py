"""The refusal text an MCP tool result carries in `content`.

data-mcp, analysis-mcp, presentation-mcp and the harness's combined server
each return refusals whose `content` ends in the refusal envelope as one
line of compact JSON, so a client that shows its model only `content` still
sees the code, the retry mode and the fix. `refusal_text` renders that text
for all four. `refusal_code` reads the code from a refusal's
`structuredContent`. `detail_sentence` turns an upstream service's `detail`
fragment into a sentence of a refusal's message. `REPOST_RECOVERS_CODES` are the
refusal codes the same request sent once more can get past.

Every refusal from those four also carries its code in `_meta` under
`REFUSAL_META_KEY` (`refusal_meta`), where the combined server reads it.
`structuredContent` cannot serve: presentation-mcp answers an MCP Apps host
with a view there. MCP hosts keep `_meta` out of the model's context.

`RetryMode` is the closed set of ways a caller reacts to a refusal. `refusal_result`
builds the tool result of a refusal for all three servers. `render_validation_errors_without_input`
and `render_validation_errors_with_input` render a pydantic `ValidationError` for a
refusal's detail.

An exception no typed handling anticipated answers `internal_error`. Its
text can hold a bucket path, a URL or a service account, so the reply
carries none of it: `log_unexpected_error` logs the exception under the trace
id, and `internal_error_message` is the fixed text that answers.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from fastmcp.tools import ToolResult
from pydantic import ValidationError

from common.telemetry import current_trace_id


class RetryMode(StrEnum):
    """How a caller should react to a refusal, distinct from the code that caused it."""

    CORRECT_AND_RETRY = "correct_and_retry"
    REFRESH_THEN_RETRY = "refresh_then_retry"
    RETRY_AFTER_DELAY = "retry_after_delay"
    DO_NOT_RETRY = "do_not_retry"


# The tool result `_meta` key under which a refusal carries its code.
REFUSAL_META_KEY = "org.one.dfo/refusal"

# The `fix.kind` of a refusal whose code alone does not say whose failure it
# is. Every server that answers the code sets it, from this one place.
#
# On `upstream_error`, the upstream service failed of itself (a 5xx, an answer
# with no problem document, a call that got no answer, or a response the server
# could not use). An `upstream_error` without it is a refusal of the request
# under a code the server does not map.
SERVICE_FAILURE = "service_failure"
# On `upstream_error`, data-mcp refused a definition dfo-apis would not
# register, and another definition gets past it.
SPEC_NOT_REGISTERED = "spec_not_registered"
# On `frame_integrity_failed`, the frame data-mcp minted under one content
# version reads back wrong, and a narrower scope mints another. Any other
# stored frame that fails its check is the store's fault.
MINTED_FRAME = "minted_frame"

# The codes a request sent once more, unchanged, can get past.
# `upstream_version_changed` comes from a read of a source's newest version (the
# analysis runner's Spec and `latest` roots and recipe replays, data-mcp's mint) whose
# upstream refreshed twice while it loaded. dfo-apis caches rate tables by refresh
# date, so the next request loads the refreshed table and reads the new version. A
# ref pinned to a version that is gone refuses with another code. Each caller sends
# the request once more, at once, and answers a second refusal as it stands.
REPOST_RECOVERS_CODES = frozenset({"upstream_version_changed"})


def refusal_text(
    *,
    message: str,
    code: str,
    retry_mode: str,
    fix: dict[str, Any],
    retry_after_s: float | None = None,
    preamble: str | None = None,
) -> str:
    """`message`, a blank line, then `code`, `retry_mode`, `fix` and
    `retry_after_s` when set as one line of compact JSON.

    `preamble`, when given, comes first, followed by a blank line. A partial
    success names what resolved before the refusal says what did not.
    """
    envelope: dict[str, Any] = {"code": code, "retry_mode": retry_mode, "fix": fix}
    if retry_after_s is not None:
        envelope["retry_after_s"] = retry_after_s
    text = f"{message}\n\n{json.dumps(envelope, separators=(',', ':'))}"
    return f"{preamble}\n\n{text}" if preamble else text


def refusal_result(
    *,
    code: str,
    retry_mode: RetryMode,
    message: str,
    fix: dict[str, Any],
    retry_after_s: float | None = None,
    upstream_code: str | None = None,
    preamble: str | None = None,
    structured_extra: Mapping[str, Any] | None = None,
    structured_content: Mapping[str, Any] | None = None,
    meta_extra: Mapping[str, Any] | None = None,
) -> ToolResult:
    """The `ToolResult` of a refusal: an error whose `content` is `refusal_text`.

    `structured_content` is `{code, retry_mode, message, fix}` followed by
    `structured_extra`, in the order the caller gives it, or `structured_content`
    as given when set. `meta` is `refusal_meta` of `code` and `upstream_code`, with
    `meta_extra` added to the refusal's entry.
    """
    meta = refusal_meta(code=code, upstream_code=upstream_code)
    if meta_extra:
        meta[REFUSAL_META_KEY] |= meta_extra
    if structured_content is None:
        structured_content = {
            "code": code,
            "retry_mode": retry_mode.value,
            "message": message,
            "fix": fix,
        } | dict(structured_extra or {})
    return ToolResult(
        content=refusal_text(
            message=message,
            code=code,
            retry_mode=retry_mode.value,
            fix=fix,
            retry_after_s=retry_after_s,
            preamble=preamble,
        ),
        structured_content=dict(structured_content),
        meta=meta,
        is_error=True,
    )


_MAX_RENDERED_VALIDATION_ERRORS = 5
_MAX_RENDERED_INPUT_CHARS = 80


def render_validation_errors_without_input(exc: ValidationError) -> str:
    """Render `exc`'s errors as `location: message` pairs, without the raw input they failed on.

    `str(exc)` embeds pydantic-core's `input_value` for each failing field. For an
    `ArtifactEntry`, that's the artifact's raw, un-stripped dict -- `extra="ignore"`
    only drops its `url` on a successful build, so a validation failure on the
    same field would otherwise render that link straight into a refusal detail.
    `include_url=False` refers to pydantic's own per-error docs link
    (errors.pydantic.dev/...), not the artifact link; paired with `include_input=False`,
    neither the docs link nor the raw input value is rendered. Capped at
    `_MAX_RENDERED_VALIDATION_ERRORS` so a payload with many failing fields can't blow
    up the refusal string.
    """
    errors = exc.errors(include_url=False, include_input=False)
    rendered = [
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in errors[:_MAX_RENDERED_VALIDATION_ERRORS]
    ]
    omitted = len(errors) - len(rendered)
    if omitted > 0:
        rendered.append(f"... and {omitted} more")
    return "; ".join(rendered)


def render_validation_errors_with_input(exc: ValidationError) -> str:
    """One line per error in `exc`, each carrying the dotted field location
    and the message, plus the offending input when its own repr is short
    enough to stay readable. Pydantic's own `ValidationError.__str__` also
    prepends a "N validation errors for `<ClassName>`" header naming the
    internal model class and appends a link to pydantic's own error-code
    docs per error -- neither belongs in a refusal a caller reads, so this
    renders the errors itself instead of calling that method.
    """
    lines = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        line = f"{location}: {error['msg']}"
        if "input" in error:
            rendered_input = repr(error["input"])
            if len(rendered_input) <= _MAX_RENDERED_INPUT_CHARS:
                line = f"{line} (got {rendered_input})"
        lines.append(line)
    return "\n".join(lines)


def detail_sentence(detail: str) -> str:
    """`detail`, an upstream fragment, as its own sentence, with a capital first letter and a
    closing stop. A fragment that opens with an identifier, a first word holding `_` or
    `.` such as `frame_ref`, keeps it as written. An empty fragment stays empty."""
    text = detail.strip()
    if not text:
        return text
    if not {"_", "."} & set(text.split(maxsplit=1)[0]):
        text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."


def refusal_meta(*, code: str, upstream_code: str | None = None) -> dict[str, Any]:
    """The `_meta` of a refusal with `code`: `{"code": code}` under
    `REFUSAL_META_KEY`, with `upstream_code` added when the refusal names the
    upstream service's own code."""
    refusal = {"code": code}
    if upstream_code is not None:
        refusal["upstream_code"] = upstream_code
    return {REFUSAL_META_KEY: refusal}


def refusal_code(structured: Mapping[str, Any] | None) -> str | None:
    """The code of the refusal envelope in `structured`, or `None` when it
    names none."""
    body = structured or {}
    code = body.get("code")
    return str(code) if code else None


def log_unexpected_error(log: logging.Logger, what: str) -> None:
    """Log the exception being handled at ERROR, with its traceback and the
    trace id (`common.telemetry.current_trace_id`).

    Call it inside the `except` block, so the record carries the exception.
    `what` says what failed, such as the tool's name.
    """
    log.exception("%s raised an unexpected error trace_id=%s", what, current_trace_id())


def internal_error_message(*, subject: str) -> str:
    """The fixed text of an `internal_error` reply: `subject` failed on the
    server, and the failure can be reported with the time of the call and the
    name of what was called."""
    return (
        f"{subject} failed on the server with an unexpected error. Repeating the "
        "same call is unlikely to help. Report it with the time of the call and "
        "the name of what was called."
    )
