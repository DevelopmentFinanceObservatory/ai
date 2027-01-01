"""The refusal an MCP tool result has, as prose in `content` and as an envelope in `_meta`.

`structuredContent` cannot serve for the envelope, since presentation-mcp answers an MCP Apps host
with a view there. This module imports no MCP library, so that `harness.wire` and
`harness.pipeline.contracts` stay leaves.

An unexpected exception's text can contain a bucket path, a URL or a service account, so it is
logged and the reply is a fixed text.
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


RETRY_MODE_BY_ACTION: Mapping[Action, RetryMode] = {
    "retry": RetryMode.RETRY_AFTER_DELAY,
    "fix": RetryMode.CORRECT_AND_RETRY,
    "stop": RetryMode.DO_NOT_RETRY,
}


# The contract's action for these is `fix`, but the credential is the calling service's, and no
# argument of a tool call mends it. dfo-apis also answers `unauthenticated` to a build too large for
# an anonymous caller, which a narrower definition mends, and names that request in `next`.
_CREDENTIAL_CODES = frozenset({"unauthenticated", "invalid_api_key"})


# Must match `harness.settings.Settings.turn_wall_s`.
LONGEST_TURN_S = 600.0


def _outlasts_the_turn(problem: V2Problem) -> bool:
    """True also for a day's allowance that is used up."""
    wait = problem.retry_after_s
    return problem.code == ALLOWANCE_EXHAUSTED or (wait is not None and wait > LONGEST_TURN_S)


def _relayed_action(problem: V2Problem) -> Action:
    """`stop` for a refused credential with no `next`, and for a hopeless retry."""
    refused_credential = problem.code in _CREDENTIAL_CODES and not problem.next
    hopeless_retry = problem.action == "retry" and _outlasts_the_turn(problem)
    return "stop" if refused_credential or hopeless_retry else problem.action


def fenced_detail(detail: str) -> str:
    """Fenced because a model reads it, and a publisher's catalogue can word it."""
    return fenced_value(detail, limit=MAX_DETAIL_CHARS)


def fenced_alternatives(
    alternatives: Iterable[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    return tuple(
        {**entry, "label": fenced_value(label)}
        if isinstance(label := entry.get("label"), str)
        else dict(entry)
        for entry in alternatives
    )


def relayed_problem(problem: V2Problem) -> V2Problem:
    """`document` stays as answered."""
    return replace(
        problem,
        action=_relayed_action(problem),
        detail=None if problem.detail is None else fenced_detail(problem.detail),
        alternatives=fenced_alternatives(problem.alternatives),
    )


_RETRY_MODE_BY_VALUE: Mapping[str, RetryMode] = {mode.value: mode for mode in RetryMode}


@dataclass(frozen=True, kw_only=True)
class RefusalEnvelope:
    code: str
    retry_mode: RetryMode
    message: str
    fix: dict[str, Any]
    retry_after_s: float | None = None
    upstream_code: str | None = None

    def structured(self) -> dict[str, Any]:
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
        """`None` for a payload that is no envelope. Values are kept as given, and other keys are
        ignored.
        """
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
    """`do_not_retry` whatever a code table says: the upstream gave nothing that a repeat would
    mend.
    """
    return code == UPSTREAM_ERROR and retry_after_s is None


# The `fix.kind` of a refusal whose code alone does not say whose failure it is. On `upstream_error`
# it says the upstream service failed of itself. Without it, the server refused the request under a
# code it does not map.
SERVICE_FAILURE = "service_failure"
# On `frame_integrity_failed`: a frame data-mcp minted reads back wrong, and a narrower scope mints
# another. Any other stored frame that fails its check is the store's fault.
MINTED_FRAME = "minted_frame"
# On `rollup_not_summable`: two of the series share amounts, so their total counts those twice.
SERIES_COUNTED_TWICE = "series_counted_twice"

# On a ceiling refusal: the build is over what dfo-apis makes for a caller who is not signed in.
BUILD_OVER_ANONYMOUS_CAP = "build_over_anonymous_cap"

# The same request sent once more, unchanged, can get past these. `upstream_version_changed` is a
# source that refreshed twice while its newest version loaded, and a ref pinned to a gone version
# refuses with another code. A second refusal is answered as it stands.
REPOST_RECOVERS_CODES = frozenset({"upstream_version_changed"})


def refusal_text(message: str, *, preamble: str | None = None) -> str:
    """`preamble` names what a partial success resolved."""
    return f"{preamble}\n\n{message}" if preamble else message


_MAX_RENDERED_VALIDATION_ERRORS = 20


def _flat(annotation: Any) -> list[Any]:
    """Keeps an `Annotated`."""
    if hasattr(annotation, "__value__"):
        return _flat(annotation.__value__)
    if get_origin(annotation) in (Union, UnionType):
        return [member for arg in get_args(annotation) for member in _flat(arg)]
    return [annotation]


def _members(annotation: Any, seen: frozenset[type] = frozenset()) -> list[Any]:
    """A `RootModel` already in `seen` adds no members, which ends a recursive model."""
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
    return {
        str(value)
        for field in model.model_fields.values()
        for member in _members(field.annotation)
        if get_origin(member) is Literal
        for value in get_args(member)
    }


def _alias_paths(field: FieldInfo, name: str) -> list[tuple[str | int, ...]]:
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
    """The tag pydantic puts in a location for each of `members`, in order.

    Tags are not derivable from the annotation, so they are read from the errors of an object no
    member accepts. Empty when the errors do not pair with the members one to one.
    """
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
    """`loc` as dotted text, with `<key>` for every part the model's annotations do not name.

    Such a part can be a key of the caller's payload, which may be a link or other text that must
    not reach a refusal.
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
    """`exc`'s errors as `location: type` pairs, with nothing of the payload.

    pydantic's message and `input_value` can embed the input, so neither is printed. Past `cap`
    errors the pairs give way to their count and types. A log line passes `cap=None` to keep every
    pair.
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
    """The paths concern the upstream response and change nothing a caller can do, so they are
    logged.
    """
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
    """The decoder's text names a place in a body no caller sees, so it is logged alone."""
    logger.warning("%s could not be read as JSON: %s", what, exc)
    return f"the {what} could not be read as JSON"


def detail_sentence(detail: str) -> str:
    """A fragment that opens with an identifier, such as `frame_ref`, keeps its first letter."""
    text = detail.strip()
    if not text:
        return text
    if not {"_", "."} & set(text.split(maxsplit=1)[0]):
        text = text[:1].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else f"{text}."


def refusal_meta(*, code: str, upstream_code: str | None = None) -> dict[str, Any]:
    refusal = {"code": code}
    if upstream_code is not None:
        refusal["upstream_code"] = upstream_code
    return {REFUSAL_META_KEY: refusal}


def refusal_code(structured: Mapping[str, Any] | None) -> str | None:
    if (envelope := RefusalEnvelope.read(structured)) is not None:
        return str(envelope.code)
    return _tolerant_code(structured)


def _tolerant_code(structured: Mapping[str, Any] | None) -> str | None:
    """Any truthy code, for a payload that is not a `RefusalEnvelope`."""
    body = structured or {}
    code = body.get("code")
    return str(code) if code else None


def log_unexpected_error(log: logging.Logger, what: str) -> None:
    """Call it inside the `except` block, so that the record has the exception."""
    log.exception("%s raised an unexpected error trace_id=%s", what, current_trace_id())


def internal_error_message(*, subject: str) -> str:
    return (
        f"{subject} failed on the server with an unexpected error. Repeating the "
        "same call is unlikely to help. Report it with the time of the call and "
        "the name of what was called."
    )
