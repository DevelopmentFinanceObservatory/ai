"""The problem document of a dfo-apis `/v2` route, read once for every client.

A `/v2` problem has an `action` (`retry`, `fix` or `stop`) where an earlier apis problem has a
boolean `retryable`, which tells the two apart.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

type Action = Literal["retry", "fix", "stop"]

_ACTIONS = frozenset({"retry", "fix", "stop"})


@dataclass(frozen=True, kw_only=True)
class V2Problem:
    """A member left out, or outside the contract's form, is `None` or empty."""

    code: str
    action: Action
    status: int | None = None
    title: str | None = None
    detail: str | None = None
    pointer: str | None = None
    parameter: str | None = None
    cause: str | None = None
    # The values the problem names, such as the `amounts` its `detail` tells of.
    params: Mapping[str, Any] = field(default_factory=dict)
    retry_after_s: float | None = None
    trace_id: str | None = None
    # On a 422 only, each with its `relation`, `label` and ready `edit`, `ask` or `dataset`.
    alternatives: tuple[dict[str, Any], ...] = ()
    # The requests that go on from here: `method`, `href` and sometimes a ready `body`.
    next: tuple[dict[str, Any], ...] = ()
    document: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @property
    def retryable(self) -> bool:
        return self.action == "retry"


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _objects(value: object) -> tuple[dict[str, Any], ...]:
    entries = value if isinstance(value, list) else []
    return tuple(dict(entry) for entry in entries if isinstance(entry, Mapping))


def _seconds(value: object) -> float | None:
    if isinstance(value, str):
        return float(value) if value.strip().isdigit() else None
    if isinstance(value, int | float) and not isinstance(value, bool) and value >= 0:
        return float(value)
    return None


def v2_problem(
    document: object, *, status: int | None = None, retry_after: str | None = None
) -> V2Problem | None:
    """`None` for anything else, a document missing `type`, `status`, `code` or `action` included.
    Its `retry_after` wins over the header.
    """
    if not isinstance(document, Mapping) or "retryable" in document:
        return None
    code, action = _text(document.get("code")), document.get("action")
    if code is None or not isinstance(action, str) or action not in _ACTIONS:
        return None
    stated = document.get("status")
    if _text(document.get("type")) is None or type(stated) is not int:
        return None
    wait = _seconds(document.get("retry_after"))
    return V2Problem(
        code=code,
        action=cast("Action", action),
        status=status if status is not None else stated,
        title=_text(document.get("title")),
        detail=_text(document.get("detail")),
        pointer=_text(document.get("pointer")),
        parameter=_text(document.get("parameter")),
        cause=_text(document.get("cause")),
        params=dict(params) if isinstance(params := document.get("params"), Mapping) else {},
        retry_after_s=wait if wait is not None else _seconds(retry_after),
        trace_id=_text(document.get("trace_id")),
        alternatives=_objects(document.get("alternatives")),
        next=_objects(document.get("next")),
        document=document,
    )


def read_v2_problem(
    body: bytes, *, status: int | None = None, retry_after: str | None = None
) -> V2Problem | None:
    """`None` for an earlier apis problem, a proxy's answer and a body that is not JSON."""
    try:
        document = json.loads(body)
    except ValueError:
        return None
    return v2_problem(document, status=status, retry_after=retry_after)
