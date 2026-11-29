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

`RetryMode` is the closed set of ways a caller reacts to a refusal. This module
imports no MCP library, so `harness.wire` and `harness.tool_contracts` stay leaves;
`common.refusal_result.refusal_result` builds the tool result of a refusal for the
three servers and the combined server.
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
from typing import Annotated, Any, Literal, Union, cast, get_args, get_origin

from pydantic import AliasChoices, AliasPath, BaseModel, RootModel, ValidationError
from pydantic.fields import FieldInfo
from pydantic_core import ErrorDetails, PydanticKnownError
from pydantic_core.core_schema import ErrorType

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


_MAX_RENDERED_VALIDATION_ERRORS = 5


def _members(annotation: Any) -> list[Any]:
    """The annotations `annotation` stands for: an alias, an `Annotated` or a union flattened."""
    if hasattr(annotation, "__value__"):
        return _members(annotation.__value__)
    if isinstance(annotation, type) and issubclass(annotation, RootModel):
        return _members(annotation.model_fields["root"].annotation)
    origin = get_origin(annotation)
    if origin is Annotated:
        return _members(get_args(annotation)[0])
    if origin in (Union, UnionType):
        return [member for arg in get_args(annotation) for member in _members(arg)]
    return [annotation]


_MAPPING_ORIGINS = (dict, Mapping, MutableMapping)
_SEQUENCE_ORIGINS = (list, set, frozenset, Sequence)


def _models(candidates: list[Any]) -> list[type[BaseModel]]:
    return [
        member
        for candidate in candidates
        for member in _members(candidate)
        if isinstance(member, type) and issubclass(member, BaseModel)
    ]


def _tags(model: type[BaseModel]) -> set[str]:
    """The values of `model`'s `Literal` fields, which a discriminated union
    names a member by."""
    return {
        str(value)
        for field in model.model_fields.values()
        for member in _members(field.annotation)
        if get_origin(member) is Literal
        for value in get_args(member)
    }


def _aliases(field: FieldInfo, name: str) -> set[str]:
    """The names a payload can give `field`: its name, alias and validation alias."""
    names = {name}
    if field.alias:
        names.add(field.alias)
    alias = field.validation_alias
    choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
    for choice in choices:
        if isinstance(choice, str):
            names.add(choice)
        elif isinstance(choice, AliasPath):
            names.update(step for step in choice.path if isinstance(step, str))
    return names


def _type_name(annotation: Any) -> str:
    """`annotation` as pydantic writes a union member in a location, such as `int`,
    `list[int]` or `dict[str,int]`, without spaces."""
    origin = get_origin(annotation)
    if origin is None:
        return getattr(annotation, "__name__", "")
    args = ",".join("..." if arg is Ellipsis else _type_name(arg) for arg in get_args(annotation))
    return f"{getattr(origin, '__name__', '')}[{args}]"


def _location(model: type[BaseModel], loc: tuple[int | str, ...]) -> str:
    """`loc` as dotted text. A part renders as it is only when the model's
    annotations name it: a field or alias of a model on the path, the class name
    or tag of a union member, a list or tuple index, or the exact `[key]` marker.
    Every other part renders as `<key>`.

    Such a part is a key of the caller's payload, which can be a link or other
    text that must not reach a refusal, or a part the path cannot follow. It
    renders as `<key>` and the path below it keeps going through a mapping's
    value type, or ends when the path cannot be followed.
    """
    candidates: list[Any] = [model]
    parts: list[str] = []
    for part in loc:
        members = [member for candidate in candidates for member in _members(candidate)]
        if isinstance(part, int):
            if any(get_origin(member) in _SEQUENCE_ORIGINS for member in members):
                parts.append(str(part))
                candidates = [
                    arg
                    for member in members
                    if get_origin(member) in _SEQUENCE_ORIGINS
                    for arg in get_args(member)[:1]
                ]
            elif any(get_origin(member) is tuple for member in members):
                parts.append(str(part))
                candidates = [
                    args[part] if len(args) > part and args[-1] is not Ellipsis else args[0]
                    for member in members
                    if get_origin(member) is tuple and (args := get_args(member))
                    if args[-1] is Ellipsis or part < len(args)
                ]
            else:
                parts.append("<key>")
                candidates = [
                    arg
                    for member in members
                    if get_origin(member) in _MAPPING_ORIGINS
                    for arg in get_args(member)[1:]
                ]
            continue
        if part == "[key]":
            parts.append(part)
            continue
        fields = [
            field.annotation
            for member in _models(candidates)
            for name, field in member.model_fields.items()
            if part in _aliases(field, name)
        ]
        union = [
            member
            for member in _models(candidates)
            if part == member.__name__ or part in _tags(member)
        ]
        if fields:
            parts.append(part)
            candidates = fields
        elif union:
            parts.append(part)
            candidates = list(union)
        elif named := [member for member in members if _type_name(member) == part.replace(" ", "")]:
            parts.append(part)
            candidates = named
        else:
            parts.append("<key>")
            candidates = [
                arg
                for member in members
                if get_origin(member) in _MAPPING_ORIGINS
                for arg in get_args(member)[1:]
            ]
    return ".".join(parts)


# The error types whose built-in message holds nothing of the input: it has no
# placeholder, or only a placeholder the schema fills (a limit, a class, an
# expected value). The message of every other type, `union_tag_invalid` and
# `value_error` among them, can carry the input or a validator's own text.
_INPUT_FREE_ERROR_TYPES = frozenset(
    {
        "json_type", "recursion_loop", "missing", "frozen_field", "frozen_instance",
        "extra_forbidden", "invalid_key", "model_attributes_type", "default_factory_not_called",
        "none_required", "finite_number", "iterable_type", "string_type", "string_sub_type",
        "string_unicode", "string_not_ascii", "dict_type", "list_type", "tuple_type", "set_type",
        "set_item_not_hashable", "bool_type", "bool_parsing", "int_type", "int_parsing",
        "int_parsing_size", "int_from_float", "float_type", "float_parsing", "bytes_type",
        "missing_sentinel_error", "date_type", "date_from_datetime_inexact", "date_past",
        "date_future", "time_type", "datetime_type", "datetime_past", "datetime_future",
        "timezone_naive", "timezone_aware", "time_delta_type", "frozen_set_type", "callable_type",
        "arguments_type", "missing_argument", "unexpected_keyword_argument",
        "missing_keyword_only_argument", "unexpected_positional_argument",
        "missing_positional_only_argument", "multiple_argument_values", "url_type", "uuid_type",
        "decimal_type", "decimal_parsing", "complex_type", "complex_str_parsing",
        "model_type", "dataclass_type", "dataclass_exact_type", "greater_than",
        "greater_than_equal", "less_than", "less_than_equal", "multiple_of", "string_too_short",
        "string_too_long", "string_pattern_mismatch", "bytes_too_short", "bytes_too_long",
        "enum", "literal_error", "is_instance_of", "is_subclass_of", "url_too_long", "url_scheme",
        "uuid_version", "decimal_max_digits", "decimal_max_places", "decimal_whole_digits",
    }
)  # fmt: skip


def _message(error: ErrorDetails) -> str:
    """The message pydantic builds from `error`'s type and ctx when the type is in
    `_INPUT_FREE_ERROR_TYPES`, else the type.

    The message comes from `PydanticKnownError`, never from `error["msg"]`, so a
    `PydanticCustomError` that reuses a known type name cannot put its text in.
    A type whose ctx `PydanticKnownError` refuses renders as the type.

    `union_tag_invalid` names the tag found in the input, and a validator's
    message is its own text, so those render as `union_tag_invalid` and
    `value_error`; the discriminator and the expected tags, which the schema
    holds, follow a `union_tag_invalid`.
    """
    kind = error["type"]
    if kind in _INPUT_FREE_ERROR_TYPES:
        try:
            return PydanticKnownError(cast(ErrorType, kind), error.get("ctx") or None).message()
        except (TypeError, ValueError, KeyError):
            return kind
    if kind == "union_tag_invalid":
        ctx = error.get("ctx", {})
        return f"{kind} (discriminator {ctx.get('discriminator')}, expected {ctx.get('expected_tags')})"
    return kind


def render_validation_errors_without_input(exc: ValidationError, model: type[BaseModel]) -> str:
    """Render `exc`'s errors, raised validating `model`, as `location: message` pairs, or the message alone for an error with no location.

    The pairs hold nothing of the input. `location` is `_location`, with each key
    of the caller's payload as `<key>`. `message` is pydantic's own text for the
    types in `_INPUT_FREE_ERROR_TYPES` and the error type for the rest
    (`_message`), so neither `str(exc)`'s `input_value`, nor pydantic's docs
    link, nor a validator's own text reaches the result. Capped at
    `_MAX_RENDERED_VALIDATION_ERRORS` so a payload with many failing fields can't
    blow up the refusal string.
    """
    errors = exc.errors(include_url=False, include_input=False)
    rendered = [
        f"{location}: {_message(error)}"
        if (location := _location(model, error["loc"]))
        else _message(error)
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
