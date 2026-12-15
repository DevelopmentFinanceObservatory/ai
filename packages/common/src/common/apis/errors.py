from __future__ import annotations

from typing import Any

# The one code this module mints itself, for a 2xx answer outside the contract.
RESPONSE_INVALID = "response_invalid"


class LiveApisNotConfigured(RuntimeError):  # noqa: N818 -- a configuration state, not a failed call
    """A principal this call needs is unset or blank. No request was made."""


class LiveApisError(Exception):
    """An apis service call failed.

    `status` is the HTTP status and `code` the problem body's machine-readable
    code, `None` when the body is not a problem document. `constraint_id` names the
    cause of a 409. `detail` is apis' own text. A `/v2` problem's `cause` narrows its
    code, its `pointer` names the request member it refuses, and a 422 `/v2` problem's
    `alternatives` are the ready requests it offers in place of the one refused, as it
    lists them.
    """

    def __init__(
        self,
        *,
        status: int | None,
        code: str | None,
        retryable: bool,
        constraint_id: str | None = None,
        detail: str | None = None,
        cause: str | None = None,
        pointer: str | None = None,
        alternatives: tuple[dict[str, Any], ...] = (),
    ) -> None:
        self.status = status
        self.code = code
        self.retryable = retryable
        self.constraint_id = constraint_id
        self.detail = detail
        self.cause = cause
        self.pointer = pointer
        self.alternatives = alternatives
        super().__init__(f"dfo-apis call failed: status={status} code={code}")


class LiveApisTransportError(LiveApisError):
    """No response arrived, from a connection failure or a timeout."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=None, retryable=True, detail=detail)


class LiveApisUnreadableAnswerError(LiveApisError):
    """An answer arrived that cannot be read: a body that does not decode, or redirects
    that loop. Its code is `response_invalid` and no retry mends it. httpx raises these
    with no status, so `status` is `None`: tell one from a transport failure by its type
    (`LiveApisTransportError`), not by its status."""

    def __init__(self, *, detail: str) -> None:
        super().__init__(status=None, code=RESPONSE_INVALID, retryable=False, detail=detail)
