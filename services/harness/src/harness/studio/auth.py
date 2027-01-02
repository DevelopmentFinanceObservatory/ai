"""The studio auth check: one function between the routes and the token.

The bearer token is opaque: presence is required on every studio request,
and when the `STUDIO_API_TOKEN` setting is set the token must equal it (the
dev-time shared secret). `principal_for` is the only place a token is read,
so a stronger check of the calling service replaces it without touching a route.

The returned principal is a stable derivation of the token, which must not be
stored itself. A conversation is stored under the principal that created it
and keeps it for good (`conversation_principal`), so a new
`STUDIO_API_TOKEN` hides none.
"""

from __future__ import annotations

import hashlib
import secrets

from fastapi import HTTPException

from harness.settings import Settings
from harness.turn.conversation.store.store import StudioStore

_BEARER_PREFIX = "bearer "


def principal_for(authorization: str | None, *, settings: Settings) -> str:
    """Resolve an `Authorization` header to a principal id, or raise 401.

    The scheme comparison is case-insensitive per RFC 9110; the token is
    compared to `settings.studio_api_token` (when set) in constant time.
    """
    if authorization is None or not authorization.lower().startswith(_BEARER_PREFIX):
        raise HTTPException(
            status_code=401,
            detail="studio requests require an 'Authorization: Bearer <token>' header",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = authorization[len(_BEARER_PREFIX) :].strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="the bearer token is empty",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if settings.studio_api_token is not None and not secrets.compare_digest(
        token, settings.studio_api_token
    ):
        raise HTTPException(
            status_code=401,
            detail="the bearer token was not accepted",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return "u_" + hashlib.sha256(token.encode()).hexdigest()[:16]


async def conversation_principal(
    store: StudioStore, authorization: str | None, conversation_id: str, *, settings: Settings
) -> str:
    """Admit the request (`principal_for`) and name the principal `conversation_id` is
    stored under, or the request's own for one not stored yet. `STUDIO_API_TOKEN` is one
    service's secret and names no reader, so a request it admits may open any
    conversation by its id. A token that named a reader would have to be checked against
    the stored principal here. With none set, each bearer opens only its own."""
    principal = principal_for(authorization, settings=settings)
    if settings.studio_api_token is None:
        return principal
    return await store.stored_principal(conversation_id) or principal
