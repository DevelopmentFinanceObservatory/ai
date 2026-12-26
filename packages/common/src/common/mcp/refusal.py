"""The refusal text an MCP tool result carries in `content`.

data-mcp, analysis-mcp, presentation-mcp and the harness's combined server return
refusals whose `content` is prose: the message says what failed and the call to send
next, with every id and value from the fix the model copies. `refusal_text` renders it,
`refusal_code` reads a code from `structuredContent`, `detail_sentence` turns an upstream
`detail` fragment into a sentence, and `REPOST_RECOVERS_CODES` are the codes the same
request sent once more can get past.

Every refusal carries its envelope, code, retry mode and fix, in `_meta` under
`REFUSAL_META_KEY` (`refusal_meta`), where the combined server and Studio read it;
`structuredContent` cannot serve, since presentation-mcp answers an MCP Apps host with a
view there, and hosts keep `_meta` out of the model's context.

`RetryMode` is the closed set of ways a caller reacts, and `RefusalEnvelope` is one
refusal's fields. This module imports no MCP library, so `harness.wire` and
`harness.pipeline.contracts` stay leaves; `common.mcp.refusal_result.refusal_result`
builds the tool result.

An exception no typed handling anticipated answers `internal_error`. Its text can hold
a bucket path, a URL or a service account, so the reply carries none of it:
`log_unexpected_error` logs the exception under the trace id and
`internal_error_message` is the fixed text that answers.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import lru_cache, reduce
from operator import or_
from types import UnionType
from typing import Annotated, Any, Literal, Self, Union, get_args, get_origin

from pydantic import AliasChoices, AliasPath, BaseModel, RootModel, TypeAdapter, ValidationError
from pydantic.errors import PydanticUserError
from pydantic.fields import FieldInfo

from common.apis.v2_problem import Action, V2Problem
from common.mcp.allowance import ALLOWANCE_EXHAUSTED
from common.mcp.echoed_text import MAX_DETAIL_CHARS, fenced_value
from common.mcp.meta_keys import REFUSAL_META_KEY
from common.reading.lists import joined
from common.telemetry.tracing import current_trace_id

logger = logging.getLogger(__name__)


class RetryMode(StrEnum):
    """How a caller should react to a refusal, distinct from the code that caused it."""

    CORRECT_AND_RETRY = "correct_and_retry"
    REFRESH_THEN_RETRY = "refresh_then_retry"
    RETRY_AFTER_DELAY = "retry_after_delay"
    DO_NOT_RETRY = "do_not_retry"


# How a caller reacts to a `/v2` problem, by the `action` it is relayed with
# (`relayed_problem`).
RETRY_MODE_BY_ACTION: Mapping[Action, RetryMode] = {
    "retry": RetryMode.RETRY_AFTER_DELAY,
    "fix": RetryMode.CORRECT_AND_RETRY,
    "stop": RetryMode.DO_NOT_RETRY,
}


# The codes of a refused service credential. The contract's action for them is `fix`, but the
# credential is the calling service's own, and no argument of a tool call mends it. dfo-apis
# also answers `unauthenticated` to a build too large for an anonymous caller, which a narrower
# definition mends, and names that request in the problem's `next`.
_CREDENTIAL_CODES = frozenset({"unauthenticated", "invalid_api_key"})


# The longest a Studio turn runs, in seconds (`harness.settings.Settings.turn_wall_s`).
LONGEST_TURN_S = 600.0


def _outlasts_the_turn(problem: V2Problem) -> bool:
    """Whether the call `problem` refused cannot pass within the turn that made it: the wait
    it names is longer than a turn runs, or a day's allowance is used up."""
    wait = problem.retry_after_s
    return problem.code == ALLOWANCE_EXHAUSTED or (wait is not None and wait > LONGEST_TURN_S)


def _relayed_action(problem: V2Problem) -> Action:
    """What a tool's refusal tells its caller to do about `problem`: its own `action`, or
    `stop` for a refused credential, which no corrected call mends, unless its `next` names
    a request, and for a retry that cannot pass this turn (`_outlasts_the_turn`)."""
    refused_credential = problem.code in _CREDENTIAL_CODES and not problem.next
    hopeless_retry = problem.action == "retry" and _outlasts_the_turn(problem)
    return "stop" if refused_credential or hopeless_retry else problem.action


def fenced_detail(detail: str) -> str:
    """A `/v2` problem's `detail`, fenced and capped to `MAX_DETAIL_CHARS`
    (`common.mcp.echoed_text.fenced_value`): a model reads it, and a publisher's catalogue
    can word it."""
    return fenced_value(detail, limit=MAX_DETAIL_CHARS)


def fenced_alternatives(
    alternatives: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """A `/v2` problem's `alternatives`, each with its `label` fenced and capped to
    `MAX_LABEL_CHARS` (`common.mcp.echoed_text.fenced_value`) and the rest as answered."""
    return tuple(
        {**entry, "label": fenced_value(label)}
        if isinstance(label := entry.get("label"), str)
        else dict(entry)
        for entry in alternatives
    )


def relayed_problem(problem: V2Problem) -> V2Problem:
    """`problem` as a tool's refusal relays it: its text fenced (`fenced_detail`,
    `fenced_alternatives`), and its action the one that helps the caller
    (`_relayed_action`). `document` stays as answered."""
    return replace(
        problem,
        action=_relayed_action(problem),
        detail=None if problem.detail is None else fenced_detail(problem.detail),
        alternatives=fenced_alternatives(problem.alternatives),
    )


_RETRY_MODE_BY_VALUE: Mapping[str, RetryMode] = {mode.value: mode for mode in RetryMode}


@dataclass(frozen=True, kw_only=True)
class RefusalEnvelope:
    """The refusal a DFO MCP tool answers with. `structured` is its
    `structuredContent`; `common.mcp.refusal_result.refusal_result` renders the result."""

    code: str
    retry_mode: RetryMode
    message: str
    fix: dict[str, Any]
    retry_after_s: float | None = None
    upstream_code: str | None = None

    def structured(self) -> dict[str, Any]:
        """`code`, `retry_mode`'s value, `message` and `fix`, then `retry_after_s` and
        `upstream_code` when not `None`."""
        return (
            {
                "code": self.code,
                "retry_mode": self.retry_mode.value,
                "message": self.message,
                "fix": self.fix,
            }
            | ({} if self.retry_after_s is None else {"retry_after_s": self.retry_after_s})
            | ({} if self.upstream_code is None else {"upstream_code": self.upstream_code})
        )

    @classmethod
    def read(cls, structured: Mapping[str, object] | None) -> Self | None:
        """`structured` as an envelope when it is one, else `None`. It is one when
        `code` is a non-empty `str`, `retry_mode` a `str` naming a `RetryMode`,
        `message` a `str`, `fix` a `dict`, `retry_after_s` absent, `None`, or an int
        or float that is not a bool, and `upstream_code` absent, `None` or a `str`.
        Values are kept as given: an int wait stays an int and `fix` is the same
        dict. Other keys are ignored.

        Each harness reader of a tool's refusal takes this path first and keeps its
        own tolerant reading for a payload that is not an envelope."""
        if not isinstance(structured, Mapping):
            return None
        code = structured.get("code")
        mode = structured.get("retry_mode")
        retry_mode = _RETRY_MODE_BY_VALUE.get(mode) if isinstance(mode, str) else None
        message = structured.get("message")
        fix = structured.get("fix")
        wait = structured.get("retry_after_s")
        upstream_code = structured.get("upstream_code")
        if not (
            isinstance(code, str)
            and code
            and retry_mode is not None
            and isinstance(message, str)
            and isinstance(fix, dict)
            and (wait is None or (isinstance(wait, int | float) and not isinstance(wait, bool)))
            and (upstream_code is None or isinstance(upstream_code, str))
        ):
            return None
        return cls(
            code=code,
            retry_mode=retry_mode,
            message=message,
            fix=fix,
            retry_after_s=wait,
            upstream_code=upstream_code,
        )


UPSTREAM_ERROR = "upstream_error"


def is_upstream_error_without_wait(code: str, retry_after_s: float | None) -> bool:
    """Whether a refusal under `code` is an `upstream_error` naming no wait, which is
    `do_not_retry` whatever a code table says: the upstream marked it non-retryable or
    answered with nothing usable, and its message says a repeat is unlikely to help."""
    return code == UPSTREAM_ERROR and retry_after_s is None


# The `fix.kind` of a refusal whose code alone does not say whose failure it is; every
# server sets it from here. On `upstream_error` it says the upstream service failed of
# itself (a 5xx, an answer with no problem document, no answer, or an unusable
# response); without it the server refused the request under a code it does not map.
SERVICE_FAILURE = "service_failure"
# On `upstream_error`: a definition dfo-apis' importer refuses to a `/v2` dataset, and
# another definition gets past it.
SPEC_NOT_REGISTERED = "spec_not_registered"
# On `frame_integrity_failed`: the frame data-mcp minted under one content version reads
# back wrong, and a narrower scope mints another. Any other stored frame that fails its
# check is the store's fault.
MINTED_FRAME = "minted_frame"
# On `rollup_not_summable`: two of the series share amounts, so their total surely counts
# those twice. It is the cause dfo-apis states for any calculation that does.
SERIES_COUNTED_TWICE = "series_counted_twice"

# On a ceiling refusal: the build is over what dfo-apis makes for a caller who is not signed
# in. It is the cause dfo-apis states for one.
BUILD_OVER_ANONYMOUS_CAP = "build_over_anonymous_cap"

# The codes a request sent once more, unchanged, can get past.
# `upstream_version_changed` comes from a read of a source's newest version whose upstream
# refreshed twice while it loaded; dfo-apis caches rate tables by refresh date, so the
# next request reads the new version. A ref pinned to a gone version refuses with another
# code. Each caller sends the request once more at once and answers a second refusal as it
# stands.
REPOST_RECOVERS_CODES = frozenset({"upstream_version_changed"})


def refusal_text(message: str, *, preamble: str | None = None) -> str:
    """`message`, the whole of a refusal's text.

    `preamble`, when given, comes first, followed by a blank line. A partial
    success names what resolved before the refusal says what did not.
    """
    return f"{preamble}\n\n{message}" if preamble else message


# The most validation errors a refusal names one by one; past it they are counted.
_MAX_RENDERED_VALIDATION_ERRORS = 20


def _flat(annotation: Any) -> list[Any]:
    """The union members `annotation` stands for: an alias and a union flattened, an
    `Annotated` kept."""
    if hasattr(annotation, "__value__"):
        return _flat(annotation.__value__)
    if get_origin(annotation) in (Union, UnionType):
        return [member for arg in get_args(annotation) for member in _flat(arg)]
    return [annotation]


def _members(annotation: Any, seen: frozenset[type] = frozenset()) -> list[Any]:
    """The types `annotation` stands for: `_flat` with `Annotated` removed and a
    `RootModel` replaced by its root. A `RootModel` already in `seen` adds no members."""
    members: list[Any] = []
    for member in _flat(annotation):
        if get_origin(member) is Annotated:
            members.extend(_members(get_args(member)[0], seen))
        elif isinstance(member, type) and issubclass(member, RootModel):
            if member not in seen:
                root = member.model_fields["root"].annotation
                members.extend(_members(root, seen | {member}))
        else:
            members.append(member)
    return members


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
    """The values of `model`'s `Literal` fields, which name a discriminated union member."""
    return {
        str(value)
        for field in model.model_fields.values()
        for member in _members(field.annotation)
        if get_origin(member) is Literal
        for value in get_args(member)
    }


def _alias_paths(field: FieldInfo, name: str) -> list[tuple[str | int, ...]]:
    """The paths a payload can give `field` under: its name, alias and validation alias."""
    paths: list[tuple[str | int, ...]] = [(name,)]
    if field.alias:
        paths.append((field.alias,))
    alias = field.validation_alias
    for choice in alias.choices if isinstance(alias, AliasChoices) else [alias]:
        if isinstance(choice, str):
            paths.append((choice,))
        elif isinstance(choice, AliasPath):
            paths.append(tuple(choice.path))
    return paths


class _Sentinel(BaseModel):
    """The member added beside a union's members to read pydantic's tag for each."""


def _union_tags(members: list[Any]) -> tuple[str, ...]:
    """The tag pydantic puts in a location for each of `members`, in order. Tags
    (`int`, `list[int]`, `literal['x','y']`, a model's class name) are not derivable from
    the annotation, so they are read by validating an object no member accepts and taking
    the first location part of each error. Empty when the errors do not pair with the
    members one to one."""
    probed = tuple(members)
    if len(probed) < 2:
        return ()
    try:
        return _probe(probed)
    except TypeError:  # a member that cannot be hashed
        return ()


@lru_cache(maxsize=256)
def _probe(probed: tuple[Any, ...]) -> tuple[str, ...]:
    try:
        TypeAdapter(reduce(or_, (*probed, _Sentinel))).validate_python(object())
    except PydanticUserError:  # a member pydantic cannot build a schema for
        return ()
    except ValidationError as exc:
        errors = exc.errors(include_input=False, include_url=False)
    else:
        return ()
    if len(errors) != len(probed) + 1:
        return ()
    return tuple(str(error["loc"][0]) for error in errors[:-1])


def _location(model: object, loc: tuple[int | str, ...]) -> str:
    """`loc` as dotted text. A part renders as it is only when the model's
    annotations name it: a field or alias of a model on the path, the tag pydantic
    gives a union member (`_union_tags`), a list or tuple index, or the exact
    `[key]` marker.
    Every other part renders as `<key>`.

    Such a part is a key of the caller's payload, which can be a link or other
    text that must not reach a refusal, or a part the path cannot follow. It
    renders as `<key>` and the path below it keeps going through a mapping's
    value type, or ends when the path cannot be followed.
    """
    candidates: list[Any] = [model]
    parts: list[str] = []
    steps: list[str | int] = []  # the rest of an `AliasPath` the loc is inside
    after_steps: list[Any] = []
    for part in loc:
        if steps:
            if part == steps[0]:
                parts.append(str(part))
                steps.pop(0)
                if not steps:
                    candidates = after_steps
                continue
            steps, candidates = [], []
        members = [member for candidate in candidates for member in _members(candidate)]
        flat = [member for candidate in candidates for member in _flat(candidate)]
        flat = [member for member in flat if member is not type(None)]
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
            (field.annotation, path[1:])
            for member in _models(candidates)
            for name, field in member.model_fields.items()
            for path in _alias_paths(field, name)
            if path[0] == part
        ]
        union = [
            member
            for member in _models(candidates)
            if part == member.__name__ or part in _tags(member)
        ]
        if fields:
            parts.append(part)
            steps = list(fields[0][1])
            annotations = [annotation for annotation, _ in fields]
            after_steps = annotations if steps else []
            candidates = [] if steps else annotations
        elif union:
            parts.append(part)
            candidates = list(union)
        elif named := [
            member for member, tag in zip(flat, _union_tags(flat), strict=False) if tag == part
        ]:
            parts.append(part)
            candidates = named
        else:
            parts.append("<key>")
            if len(flat) < 2:  # a part under a union that names no member keeps its members
                candidates = [
                    arg
                    for member in members
                    if get_origin(member) in _MAPPING_ORIGINS
                    for arg in get_args(member)[1:]
                ]
    return ".".join(parts)


def render_validation_errors_without_input(
    exc: ValidationError,
    model: object,
    *,
    cap: int | None = _MAX_RENDERED_VALIDATION_ERRORS,
) -> str:
    """Render `exc`'s errors, raised validating `model`, a model or a union of them, as `location: type` pairs.

    `location` is `_location`, with each key of the caller's payload as `<key>`.
    `type` is the error's type code (`missing`, `int_parsing`, `value_error`), which
    the schema fixes. The pairs hold neither pydantic's message, which can embed the
    input in its text or its ctx, nor `input_value`, nor the docs link, so no shape
    of `model` or validator can put the payload in the result. An error with no
    location renders as its type alone. Past `cap` errors, by default
    `_MAX_RENDERED_VALIDATION_ERRORS`, the pairs give way to their count and their
    types, so a payload with many failing fields cannot blow up the string and no
    list is printed in part; a log line passes `cap=None` to keep every pair.
    """
    errors = exc.errors(include_url=False, include_input=False)
    if cap is not None and len(errors) > cap:
        types = sorted({str(error["type"]) for error in errors})
        return f"{len(errors):,} errors, of type{'s' if len(types) > 1 else ''} {joined(types)}"
    return "; ".join(
        f"{location}: {error['type']}"
        if (location := _location(model, error["loc"]))
        else error["type"]
        for error in errors
    )


def shape_mismatch_detail(what: str, exc: Exception, model: type[BaseModel] | None = None) -> str:
    """The `detail` of a refusal for an upstream `what`, such as "mint response", that
    did not match the shape this service expects: how many fields failed, since the
    field paths and pydantic's codes concern the upstream response and change nothing a
    caller can do. The paths go to the log alone, which no model reads: rendered
    without input (`render_validation_errors_without_input`) when `model` names the
    shape, else as pydantic's locations and type codes, without input or docs link. An
    exception that is not a `ValidationError` logs its own text."""
    if not isinstance(exc, ValidationError):
        logger.warning("%s did not match its shape: %s: %s", what, type(exc).__name__, exc)
        return f"the {what} did not match the shape this service expects"
    count = exc.error_count()
    rendered = (
        render_validation_errors_without_input(exc, model, cap=None)
        if model is not None
        else "; ".join(
            f"{'.'.join(map(str, error['loc'])) or exc.title}: {error['type']}"
            for error in exc.errors(include_url=False, include_input=False)
        )
    )
    logger.warning("%s did not match its shape: %s", what, rendered)
    fields = "1 field" if count == 1 else f"{count:,} fields"
    return f"{fields} in the {what} did not match the shape this service expects"


def unparsed_detail(what: str, exc: Exception) -> str:
    """The `detail` of a refusal for an upstream `what`, such as "mint response body",
    that could not be read as JSON. The decoder's text names a line and column of a
    body no caller sees, so it goes to the log alone."""
    logger.warning("%s could not be read as JSON: %s", what, exc)
    return f"the {what} could not be read as JSON"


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
    code behind it, an upstream service's or a child tool's own."""
    refusal = {"code": code}
    if upstream_code is not None:
        refusal["upstream_code"] = upstream_code
    return {REFUSAL_META_KEY: refusal}


def refusal_code(structured: Mapping[str, Any] | None) -> str | None:
    """The code of the refusal envelope in `structured`, or `None` when it
    names none."""
    if (envelope := RefusalEnvelope.read(structured)) is not None:
        return str(envelope.code)
    return _tolerant_code(structured)


def _tolerant_code(structured: Mapping[str, Any] | None) -> str | None:
    """`refusal_code` of a payload that is not a `RefusalEnvelope`: any truthy code,
    as text."""
    body = structured or {}
    code = body.get("code")
    return str(code) if code else None


def log_unexpected_error(log: logging.Logger, what: str) -> None:
    """Log the exception being handled at ERROR, with its traceback and the
    trace id (`common.telemetry.tracing.current_trace_id`).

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
