from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, NamedTuple, cast

from common.canonical import canonical_digest
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY

from harness.pipeline.surface.tool_surface import (
    ToolCallResult,
    ToolSurface,
    ToolSurfaceUnavailableError,
)
from harness.pipeline.translation.discovery.deadline import (
    RESOLVED_AT_STATE_PREFIX,
    RESOLVED_STATE_PREFIX,
    DefinitionNotResolvedError,
    NoTimeLeftError,
    call_within_entry,
    canonical,
)
from harness.plan.state.slot import SessionState

RESOLVE_DEFINITION = "resolve_definition"


def _answered_part(answer: ToolCallResult) -> Mapping[str, Any] | None:
    carried = (answer.meta or {}).get(SEARCH_ANSWER_META_KEY)
    parts = carried.get("parts") if isinstance(carried, Mapping) else None
    if not isinstance(parts, list) or not parts or not isinstance(parts[0], Mapping):
        return None
    return cast(Mapping[str, Any], parts[0])


type _CallKey = tuple[str, bytes]


class _Invocation:
    """The answers of one invocation, by op and arguments. Concurrent callers with the same call
    wait on the first.

    A refusal is kept unless the same call can escape it later, and a call that did not complete is
    not kept.
    """

    def __init__(self) -> None:
        self.answers: dict[_CallKey, Answered] = {}
        self.locks: dict[_CallKey, asyncio.Lock] = {}


class _Resolving(NamedTuple):
    """The invocation a call runs in, the state its parts are stored in, and the retryable refusals
    its block met, `None` for a block that keeps none.
    """

    invocation: _Invocation
    state: SessionState | None
    retryable: dict[_CallKey, Answered] | None


_current_resolving: ContextVar[_Resolving | None] = ContextVar("resolving", default=None)


@contextmanager
def resolving_once(
    state: SessionState | None = None, *, keep_retryable: bool = False
) -> Generator[None]:
    """Ask Search each `resolve_definition` and `search` call once an invocation, inside the block.
    A block inside another shares its answers.

    Only a `definite` `resolve_definition` part is kept in session state, for the turn. A refusal is
    kept for the invocation alone, and one the same call can escape later only by a block opened
    with `keep_retryable`. A translation opens one, so its steps share a Search outage. A planner
    entry keeps none, so a proposal answered "propose it again" asks Search again.
    """
    outer = _current_resolving.get()
    invocation = outer.invocation if outer is not None else _Invocation()
    if state is None and outer is not None:
        state = outer.state
    token = _current_resolving.set(_Resolving(invocation, state, {} if keep_retryable else None))
    try:
        yield
    finally:
        _current_resolving.reset(token)


def _resolved_key(arguments: Mapping[str, object]) -> str:
    return RESOLVED_STATE_PREFIX + canonical_digest(dict(arguments))


def _resolved_at_key(stored_key: str) -> str:
    return RESOLVED_AT_STATE_PREFIX + stored_key.removeprefix(RESOLVED_STATE_PREFIX)


class Answered(NamedTuple):
    """A call's answer and the time the call was made, `None` when no time is known."""

    answer: ToolCallResult
    at: datetime | None


async def answered_once_at(
    op: str, arguments: Mapping[str, object], call: Callable[[], Awaitable[ToolCallResult]]
) -> Answered:
    """The one answer the invocation has for the call, made with `call` when there is none. An
    answer the turn has keeps the time its call was made.
    """
    resolving = _current_resolving.get()
    if resolving is None:
        at = datetime.now(UTC)
        return Answered(await call(), at)
    invocation, state, retryable = resolving
    key = (op, canonical(arguments))
    stored_key = _resolved_key(arguments) if op == RESOLVE_DEFINITION else None
    async with invocation.locks.setdefault(key, asyncio.Lock()):
        kept = invocation.answers.get(key)
        if kept is None and retryable is not None:
            kept = retryable.get(key)
        if kept is not None:
            return kept
        stored = state.get(stored_key) if state is not None and stored_key is not None else None
        if isinstance(stored, Mapping):
            assert state is not None and stored_key is not None
            stored_at = state.get(_resolved_at_key(stored_key))
            return Answered(
                ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [stored]}}),
                datetime.fromisoformat(stored_at) if isinstance(stored_at, str) else None,
            )
        at = datetime.now(UTC)
        answered = Answered(await call(), at)
        answer = answered.answer
        if not (answer.is_error and refusal_retryable(answer)):
            invocation.answers[key] = answered
        elif stored_key is not None and retryable is not None:
            retryable[key] = answered
        part = None if answer.is_error else _answered_part(answer)
        if (
            state is not None
            and stored_key is not None
            and part is not None
            and part.get("status") == "definite"
        ):
            state[stored_key] = part
            state[_resolved_at_key(stored_key)] = at.isoformat()
        return answered


def refusal_retryable(answer: ToolCallResult) -> bool:
    """Whether `answer`, a data-mcp refusal, can succeed if the same call is made later. Any refusal
    not marked `retry_after_delay` is Search's answer to the call as made.
    """
    return (answer.structured_content or {}).get("retry_mode") == "retry_after_delay"


async def resolve_definition(
    surface: ToolSurface,
    *,
    spec_id: str,
    scope_options: Sequence[str] = (),
    set: Mapping[str, Any] | None = None,
    clear: Sequence[str] = (),
) -> Mapping[str, Any]:
    part, _ = await resolve_definition_at(
        surface, spec_id=spec_id, scope_options=scope_options, set=set, clear=clear
    )
    return part


async def resolve_definition_at(
    surface: ToolSurface,
    *,
    spec_id: str,
    scope_options: Sequence[str] = (),
    set: Mapping[str, Any] | None = None,
    clear: Sequence[str] = (),
) -> tuple[Mapping[str, Any], datetime | None]:
    """The part describing the dataset `spec_id` under the edit asked, and the time the call was
    made.

    With `scope_options`, `set` or `clear` the part describes the dataset the edit stores. dfo-apis
    stores the definition of every dataset it names, which the plan's `get_data` reads.

    Raises:
        DefinitionNotResolvedError: If the call did not complete, data-mcp refused it, or the
            answer has no part.
    """
    arguments: dict[str, object] = {"spec_id": spec_id}
    if scope_options:
        arguments["scope_options"] = list(scope_options)
    if set:
        arguments["set"] = dict(set)
    if clear:
        arguments["clear"] = list(clear)

    def call() -> Awaitable[ToolCallResult]:
        return call_within_entry(
            surface, op=RESOLVE_DEFINITION, arguments=arguments, keep_when_cut=True
        )

    try:
        answer, at = await answered_once_at(RESOLVE_DEFINITION, arguments, call)
    except ToolSurfaceUnavailableError as exc:
        raise DefinitionNotResolvedError(
            str(exc), retryable=exc.retryable, not_issued=isinstance(exc, NoTimeLeftError)
        ) from exc
    if answer.is_error:
        refusal = answer.structured_content or {}
        if refusal_retryable(answer):
            raise DefinitionNotResolvedError(
                str(refusal.get("message") or answer.text), retryable=True
            )
        stated = refusal.get("upstream_code") or refusal.get("code")
        code = str(stated) if stated else None
        fix = refusal.get("fix")
        fix = fix if isinstance(fix, Mapping) else {}
        cause = fix.get("cause")
        offered = fix.get("alternatives")
        detail = fix.get("detail")
        raise DefinitionNotResolvedError(
            f"Search no longer resolves it ({code})" if code else "Search no longer resolves it",
            retryable=False,
            refused=True,
            code=code,
            cause=cause if isinstance(cause, str) else None,
            alternatives=_offered(offered),
            detail=detail if isinstance(detail, str) and detail else None,
        )
    part = _answered_part(answer)
    if part is None:
        raise DefinitionNotResolvedError(
            "Search returns nothing for it", retryable=False, no_part=True
        )
    return part, at


def _offered(raw: object) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for item in raw if isinstance(raw, list) else ():
        fields = dict(item) if isinstance(item, Mapping) else {}
        ref, label = fields.get("ref"), fields.get("label")
        if isinstance(ref, str) and isinstance(label, str):
            pairs.append((ref, label))
    return tuple(pairs)
