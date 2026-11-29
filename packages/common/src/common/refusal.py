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
builds the tool result of a refusal for all three servers and the combined server.
`render_validation_errors_without_input` renders a pydantic `ValidationError` for a
refusal's detail.

An exception no typed handling anticipated answers `internal_error`. Its
text can hold a bucket path, a URL or a service account, so the reply
carries none of it: `log_unexpected_error` logs the exception under the trace
id, and `internal_error_message` is the fixed text that answers.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, MutableMapping, Sequence
from enum import StrEnum
from types import UnionType
from typing import Annotated, Any, Union, get_args, get_origin

from fastmcp.tools import ToolResult
from pydantic import BaseModel, ValidationError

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

    `structured_content` is `{code, retry_mode, message, fix}`, then `retry_after_s`
    and `upstream_code` when set, then `structured_extra`. A caller whose
    `structuredContent` is another shape, such as a view, passes it whole as
    `structured_content`; it then carries none of those fields. Passing both raises
    `ValueError`. `meta` is `refusal_meta` of `code` and `upstream_code`, with
    `meta_extra` added to the refusal's entry; `meta_extra` holding `code` or
    `upstream_code` raises `ValueError`.
    """
    if structured_content is not None and structured_extra is not None:
        raise ValueError("pass structured_content or structured_extra, not both")
    if meta_extra and {"code", "upstream_code"} & meta_extra.keys():
        raise ValueError("meta_extra cannot carry code or upstream_code")
    meta = refusal_meta(code=code, upstream_code=upstream_code)
    if meta_extra:
        meta[REFUSAL_META_KEY] |= meta_extra
    if structured_content is None:
        structured_content = (
            {"code": code, "retry_mode": retry_mode.value, "message": message, "fix": fix}
            | ({} if retry_after_s is None else {"retry_after_s": retry_after_s})
            | ({} if upstream_code is None else {"upstream_code": upstream_code})
            | dict(structured_extra or {})
        )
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


def _members(annotation: Any) -> list[Any]:
    """The annotations `annotation` stands for: an `Annotated` or a union flattened."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _members(get_args(annotation)[0])
    if origin in (Union, UnionType):
        return [member for arg in get_args(annotation) for member in _members(arg)]
    return [annotation]


def _location(model: type[BaseModel], loc: tuple[int | str, ...]) -> str:
    """`loc` as dotted text, with each `str` part that is not a field of a model
    on the path replaced by `<key>`.

    A part below a mapping field is a key of the caller's payload, which can be a
    link or other text that must not reach a refusal. The path is followed through
    `model`'s annotations. A `str` part that matches no model field on it, whether
    a mapping key, a union tag or a part the path cannot follow, renders as
    `<key>`, as does every part below it. A pydantic marker such as `[key]` and an
    `int` index render as they are.
    """
    candidates: list[Any] = [model]
    parts: list[str] = []
    for part in loc:
        if isinstance(part, int):
            parts.append(str(part))
            candidates = [
                arg
                for candidate in candidates
                for member in _members(candidate)
                if get_origin(member) in (list, set, frozenset, tuple, Sequence)
                for arg in get_args(member)[:1]
            ]
            continue
        if part.startswith("["):
            parts.append(part)
            continue
        fields = [
            field.annotation
            for candidate in candidates
            for member in _members(candidate)
            if isinstance(member, type) and issubclass(member, BaseModel)
            for name, field in member.model_fields.items()
            if part in (name, field.alias)
        ]
        if fields:
            parts.append(part)
            candidates = fields
            continue
        parts.append("<key>")
        candidates = [
            arg
            for candidate in candidates
            for member in _members(candidate)
            if get_origin(member) in (dict, Mapping, MutableMapping)
            for arg in get_args(member)[1:]
        ]
    return ".".join(parts)


def render_validation_errors_without_input(exc: ValidationError, model: type[BaseModel]) -> str:
    """Render `exc`'s errors, raised validating `model`, as `location: message` pairs.

    The pairs carry none of what `str(exc)` embeds: pydantic-core's `input_value`
    for each failing field, and pydantic's per-error docs link
    (errors.pydantic.dev/...). A key of the caller's payload that sits in a
    location renders as `<key>` (`_location`). `message` is pydantic's own text
    for a built-in check; a custom validator's message is whatever that validator
    wrote. Capped at `_MAX_RENDERED_VALIDATION_ERRORS` so a payload with many
    failing fields can't blow up the refusal string.
    """
    errors = exc.errors(include_url=False, include_input=False)
    rendered = [
        f"{_location(model, error['loc'])}: {error['msg']}"
        for error in errors[:_MAX_RENDERED_VALIDATION_ERRORS]
    ]
    omitted = len(errors) - len(rendered)
    if omitted > 0:
        rendered.append(f"... and {omitted} more")
    return "; ".join(rendered)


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
