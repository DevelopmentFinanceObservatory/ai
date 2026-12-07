"""Resolving a definition once per answer, with the retry rule for refusals."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, NamedTuple, cast

from common.canonical import canonical_digest
from data_mcp.search.result import SEARCH_ENVELOPE_META_KEY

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
from harness.plan.search.envelope import with_origin_showing_keys
from harness.plan.search.groups import wire_groups
from harness.plan.state.plan_slots import SessionState
from harness.plan.terms.workflow import ResolvedGroup

RESOLVE_DEFINITION = "resolve_definition"


def _answered_part(answer: ToolCallResult) -> Mapping[str, Any] | None:
    """The first part of the Search envelope `answer` carries, or `None` when it carries none."""
    envelope = (answer.meta or {}).get(SEARCH_ENVELOPE_META_KEY)
    parts = envelope.get("parts") if isinstance(envelope, Mapping) else None
    if not isinstance(parts, list) or not parts or not isinstance(parts[0], Mapping):
        return None
    return cast(Mapping[str, Any], parts[0])


# A call of one invocation, as the tool called and its arguments as RFC 8785 JSON.
type _CallKey = tuple[str, bytes]


class _Invocation:
    """The answers of one invocation (`resolving_once`), by op and arguments.

    `answers` holds every answer the invocation had, a refusal included,
    unless it is one the same call can escape later (`refusal_retryable`),
    which only a `resolve_definition` call in a block opened to keep them
    holds (`_Resolving.retryable`). A call that did not complete is not
    kept. Concurrent callers with the same tool and arguments wait on the
    first.
    """

    def __init__(self) -> None:
        self.answers: dict[_CallKey, Answered] = {}
        self.locks: dict[_CallKey, asyncio.Lock] = {}


class _Resolving(NamedTuple):
    """The invocation a call runs in, the session state its parts are read from and
    written to, and the retryable `resolve_definition` refusals its own block met,
    `None` for a block that keeps none."""

    invocation: _Invocation
    state: SessionState | None
    retryable: dict[_CallKey, Answered] | None


_current_resolving: ContextVar[_Resolving | None] = ContextVar("resolving", default=None)


@contextmanager
def resolving_once(
    state: SessionState | None = None, *, keep_retryable: bool = False
) -> Generator[None]:
    """Ask Search each `resolve_definition` and `search` call once an invocation, inside the block.

    Search answers and refusals are kept for the invocation alone; only a
    `definite` `resolve_definition` part is kept in session state, for the turn.

    The outermost block opens the invocation's answers (`_Invocation`), and
    a block inside it shares them, so concurrent identical calls anywhere in
    the invocation wait on the first (`answered_once`). A `resolve_definition`
    call whose part the turn's session state holds (`RESOLVED_STATE_PREFIX`)
    is served that part and not made; data-mcp stored its definition when it
    first answered, so the run's `get_data` finds it. Each `definite` part
    Search answers it with is stored in `state`, or, with none given, in the
    state the enclosing block uses. A refusal is kept for the invocation
    alone, so the next invocation asks again. One the same call can escape
    later (`refusal_retryable`) is kept only by a block opened with
    `keep_retryable`, for that block alone, and only for `resolve_definition`.
    A translation opens one, so its group rewrite and discovery share a
    Search outage. The planner entry and a plan card switch keep none, so a
    proposal answered "propose it again" asks Search again when proposed
    again.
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
    """The session state key the part a `resolve_definition` call with `arguments` answered is stored under."""
    return RESOLVED_STATE_PREFIX + canonical_digest(dict(arguments))


def _resolved_at_key(stored_key: str) -> str:
    """The session state key the time of the call answering the part under `stored_key` is kept under."""
    return RESOLVED_AT_STATE_PREFIX + stored_key.removeprefix(RESOLVED_STATE_PREFIX)


class Answered(NamedTuple):
    """A call's answer and the time the call was made, `None` when no time is known."""

    answer: ToolCallResult
    at: datetime | None


async def answered_once(
    op: str, arguments: Mapping[str, object], call: Callable[[], Awaitable[ToolCallResult]]
) -> ToolCallResult:
    """`call`'s answer, the call of `op` with `arguments`, or the one the turn holds for it (`resolving_once`).

    Outside `resolving_once` the call is made.
    """
    return (await answered_once_at(op, arguments, call)).answer


async def answered_once_at(
    op: str, arguments: Mapping[str, object], call: Callable[[], Awaitable[ToolCallResult]]
) -> Answered:
    """`answered_once`, with the time the call answering it was made.

    An answer the turn holds keeps the time its call was made, and a part
    stored with no time answers with none.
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
                ToolCallResult(
                    is_error=False, meta={SEARCH_ENVELOPE_META_KEY: {"parts": [stored]}}
                ),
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
    """Whether `answer`, a data-mcp refusal, can succeed if the same call is made later.

    data-mcp marks such a refusal `retry_after_delay`: Search or the
    definition store could not be reached or could not take the call. Any
    other refusal is Search's answer to the call as made.
    """
    return (answer.structured_content or {}).get("retry_mode") == "retry_after_delay"


async def resolve_definition(
    surface: ToolSurface,
    *,
    spec_id: str,
    identity: Mapping[str, Any],
    named_by: Mapping[str, Any] | None,
    groups: Sequence[ResolvedGroup] = (),
    scope_entries: Sequence[Mapping[str, Any]] = (),
) -> Mapping[str, Any]:
    """The part the Search API resolves `identity` to now (`resolve_definition_at`)."""
    part, _ = await resolve_definition_at(
        surface,
        spec_id=spec_id,
        identity=identity,
        named_by=named_by,
        groups=groups,
        scope_entries=scope_entries,
    )
    return part


async def resolve_definition_at(
    surface: ToolSurface,
    *,
    spec_id: str,
    identity: Mapping[str, Any],
    named_by: Mapping[str, Any] | None,
    groups: Sequence[ResolvedGroup] = (),
    scope_entries: Sequence[Mapping[str, Any]] = (),
    compile_scope: bool = False,
    whole: Mapping[str, str] | None = None,
) -> tuple[Mapping[str, Any], datetime | None]:
    """The part the Search API resolves `identity` to now, through data-mcp's `resolve_definition`, and the time that call was made.

    Inside `resolving_once` a call the turn already made is served its
    answer.

    `groups`, the sets a role's places were asked for as, are posted beside
    the identity (`harness.plan.search.groups.wire_groups`), so Search names them again.
    Search keeps a posted set when the role binds the one party the dataset
    publishes as its total, and answers with that `total`; otherwise only
    when it names a graph node whose members are the identity's places on
    that role (apis `resubmit_request.resubmit_named_groups`). A
    members-bound set with no node, such as the G7 read as its members, is
    dropped: its places still bind, and its name is lost.

    `scope_entries`, the explicit and carried entries of a part's stored
    scope choices (`data_mcp.search.scope.ScopeEntry` as JSON), are posted beside
    a part's base identity, and Search answers with the identity they
    compile to, under that identity's own spec_id. `compile_scope` posts
    them even when there are none, so Search states the identity's scope
    choices on its answer, which it states on a resubmit only where entries
    are posted. `whole`, `{axis, option_id?}`, asks Search for the whole of
    the part those entries compile to, and the part answered is that whole.

    `named_by` is the spec block the identity was taken from, `None` where no
    such block is on record or its rows must not name the answer. Search
    answers an identity with no words, so its part binds no rows. The part
    returned states, on its spec, the `_bound_refs` and `_resolved_sources` of
    the search that served `named_by` where they still name the answer's
    parties (`harness.plan.search.envelope.with_origin_showing_keys`), so a pin of the
    answer names a set by the user's words and not by its label alone. The
    stamp is made on a copy: the part the turn holds, served to every later
    caller, is Search's own.

    data-mcp stores the definition the part carries, on the service `surface`
    reaches, which is the one whose `get_data` retrieves it. The part is
    Search's own but for that stamp, and `resolved_spec` judges whether it is
    the dataset `spec_id` names. A part the turn holds keeps the time its call
    was made (`answered_once_at`).

    Raises:
        DefinitionNotResolvedError: If the call did not complete, data-mcp
            refused it, or the envelope holds no part.
    """
    arguments: dict[str, object] = {"spec_id": spec_id, "identity": dict(identity)}
    if groups:
        arguments["entity_groups"] = wire_groups(groups)
    if scope_entries or compile_scope or whole is not None:
        arguments["scope_entries"] = [dict(entry) for entry in scope_entries]
    if whole is not None:
        arguments["whole"] = dict(whole)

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
    return _named_part(part, named_by), at


def _named_part(part: Mapping[str, Any], named_by: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """`part`, with its spec stating the rows and source constraints of the
    search that served `named_by` (`resolve_definition_at`), as a new mapping;
    `part` itself when there is no `named_by` or no spec."""
    spec = part.get("spec")
    if not named_by or not isinstance(spec, Mapping):
        return part
    return {**part, "spec": with_origin_showing_keys(spec, origin=named_by)}


def _offered(raw: object) -> tuple[tuple[str, str], ...]:
    """The `(ref, label)` of each item of `raw`, a refusal's `fix.alternatives` as
    data-mcp relays Search's, that states both as strings; the others are left out."""
    pairs: list[tuple[str, str]] = []
    for item in raw if isinstance(raw, list) else ():
        fields = dict(item) if isinstance(item, Mapping) else {}
        ref, label = fields.get("ref"), fields.get("label")
        if isinstance(ref, str) and isinstance(label, str):
            pairs.append((ref, label))
    return tuple(pairs)
