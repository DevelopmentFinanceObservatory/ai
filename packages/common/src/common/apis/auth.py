"""Cloud Run ID tokens for calls from this service to dfo-apis.

dfo-apis's only identity boundary is Cloud Run IAM: a caller presents a Google ID
token whose audience is the apis URL, for an identity with `roles/run.invoker`.

`apis_auth_provider` returns an `IdTokenProvider` on Cloud Run (`K_SERVICE` or
`CLOUD_RUN_JOB` set), which asks the metadata server for the runtime service
account's token and caches it until `REFRESH_MARGIN_S` before expiry. Elsewhere it
returns a provider that sends no token (local development goes through
`gcloud run services proxy`). The token travels in `X-Serverless-Authorization`,
which Cloud Run checks before `Authorization` and strips, so it never collides with
an application credential.

Behind dfo-apis' public address (`APIS_PUBLIC_ADDRESS` is `true`) nothing in front of
dfo-apis checks that token, so every call also carries it in `x-dfo-service-token` for
dfo-apis to check itself. An address behind Cloudflare Access also needs the two headers
of an Access service token (`APIS_ACCESS_CLIENT_ID`, `APIS_ACCESS_CLIENT_SECRET`).
`APIS_ID_TOKEN_AUDIENCE` names the origin tokens are minted for, which the public address
needs: dfo-apis and Cloud Run both take the service's `run.app` origin alone. A setting
that would only show as a refused call is refused at startup instead.

On a `/v2` call made for a visitor the service token sits beside the headers that name the
visitor. dfo-apis counts such a call under the visitor, not under this service, only from
the release that has its own public address setting (`DFO_PUBLIC_EDGE`), so that release has
to serve before `APIS_PUBLIC_ADDRESS` is turned on.

A refresh that fails while the held token is before its `exp` logs a warning and
sends the held token, and the provider waits `REFRESH_BACKOFF_S` (cut to that `exp`)
before asking again. A failure with no unexpired token raises `ApisAuthError`; it
never degrades to an anonymous request, whose 403 would hide the cause.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from urllib.parse import urlsplit

import httpx2

logger = logging.getLogger(__name__)

# The async credential hook every dfo-apis client takes as `auth=`: called once per
# call, returning the headers to add.
type AuthProvider = Callable[[], Awaitable[Mapping[str, str]]]

TOKEN_HEADER = "X-Serverless-Authorization"
SERVICE_TOKEN_HEADER = "x-dfo-service-token"
ACCESS_ID_HEADER = "cf-access-client-id"
ACCESS_SECRET_HEADER = "cf-access-client-secret"
_COMPACT_TOKEN = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2}")


def service_token_headers(auth: Mapping[str, str]) -> dict[str, str]:
    """Reuse the invoker ID token as the application workload proof."""
    scheme, _, token = auth.get(TOKEN_HEADER, "").partition(" ")
    if scheme == "Bearer" and len(token) <= 8192 and _COMPACT_TOKEN.fullmatch(token):
        return {SERVICE_TOKEN_HEADER: token}
    return {}


METADATA_IDENTITY_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"
)

# Metadata-server tokens live an hour; refreshing five minutes early keeps an expiring
# token off a request that may queue or retry.
REFRESH_MARGIN_S = 300.0

# How long a held token is sent after a failed refresh before asking again.
REFRESH_BACKOFF_S = 15.0

_METADATA_TIMEOUT_S = 5.0
_ERROR_BODY_CHARS = 200


class ApisAuthError(RuntimeError):
    """The metadata server did not return a usable ID token. No request was made."""


class IdTokenProvider:
    """Mints and caches the runtime service account's ID token for one audience; a
    callable `AuthProvider`. Concurrent calls that find the cache stale share one
    metadata request."""

    def __init__(
        self,
        *,
        audience: str,
        transport: httpx2.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Build a provider for `audience`.

        Args:
            audience: The dfo-apis origin, e.g. `https://dfo-dev-apis-xyz.a.run.app`.
            transport: `httpx2` transport for the metadata request,
                `httpx2.MockTransport` in tests.
            clock: Wall-clock seconds, compared with the token's `exp`.
        """
        self.audience = audience
        self._transport = transport
        self._clock = clock
        self._token: str | None = None
        self._expires_at = 0.0
        self._retry_at = 0.0
        self._lock = asyncio.Lock()

    async def __call__(self) -> Mapping[str, str]:
        """The token header for one call, minting a fresh token when the cache is stale.
        A failed refresh falls back to the held token while it is before its `exp`, and
        the next `REFRESH_BACKOFF_S` of calls send it without asking again.

        Raises:
            ApisAuthError: The metadata server failed or answered something other than
                a JWT with an `exp`, and no unexpired token is held.
        """
        if not self._usable():
            async with self._lock:
                if not self._usable():
                    await self._refresh()
        return {TOKEN_HEADER: f"Bearer {self._token}"}

    def _usable(self) -> bool:
        """Whether the held token can be sent without asking the metadata server:
        before the refresh margin, or inside the back-off after a failed refresh."""
        if self._token is None:
            return False
        now = self._clock()
        return now < self._expires_at - REFRESH_MARGIN_S or now < self._retry_at

    async def _refresh(self) -> None:
        try:
            self._token, self._expires_at = await self._mint()
        except ApisAuthError:
            now = self._clock()
            remaining_s = self._expires_at - now
            if self._token is None or remaining_s <= 0:
                raise
            self._retry_at = min(now + REFRESH_BACKOFF_S, self._expires_at)
            logger.warning(
                "Refreshing the dfo-apis ID token failed; sending the held token, "
                "which expires in %.0fs",
                remaining_s,
            )

    async def _mint(self) -> tuple[str, float]:
        try:
            async with httpx2.AsyncClient(
                transport=self._transport, timeout=_METADATA_TIMEOUT_S
            ) as client:
                response = await client.get(
                    METADATA_IDENTITY_URL,
                    # `full` adds the `email` claim, which dfo-apis logs as the caller.
                    params={"audience": self.audience, "format": "full"},
                    headers={"Metadata-Flavor": "Google"},
                )
        except httpx2.HTTPError as exc:
            # A transport failure, a body that does not decode or a redirect loop.
            logger.error("Metadata server call failed minting a dfo-apis ID token: %r", exc)
            raise ApisAuthError(f"metadata server call failed: {type(exc).__name__}") from exc
        if not response.is_success:
            detail = response.text[:_ERROR_BODY_CHARS]
            logger.error(
                "Metadata server answered %d minting a dfo-apis ID token: %s",
                response.status_code,
                detail,
            )
            raise ApisAuthError(f"metadata server answered {response.status_code}: {detail}")
        token = response.text.strip()
        expires_at = _expiry(token)
        if expires_at is None:
            logger.error("Metadata server answered a dfo-apis ID token with no readable exp")
            raise ApisAuthError("metadata server answered a token with no readable exp")
        return token, expires_at


def _expiry(token: str) -> float | None:
    """The `exp` claim of a JWT, read without verifying the signature, or `None`."""
    parts = token.split(".")
    if len(parts) != 3:
        return None
    payload = parts[1]
    try:
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    # binascii.Error, UnicodeDecodeError and JSONDecodeError are all ValueErrors.
    except ValueError:
        return None
    exp = claims.get("exp") if isinstance(claims, dict) else None
    if isinstance(exp, bool) or not isinstance(exp, int | float):
        return None
    return float(exp)


async def _no_token() -> Mapping[str, str]:
    return {}


def _setting(name: str) -> str:
    return os.environ.get(name, "").strip()


def _public_address() -> bool:
    """Whether dfo-apis is called at its public address.

    Raises:
        ValueError: the setting is neither `true` nor `false`.
    """
    value = _setting("APIS_PUBLIC_ADDRESS")
    if value not in ("", "false", "true"):
        raise ValueError("APIS_PUBLIC_ADDRESS is `true` or `false`")
    return value == "true"


def _audience(base_url: str, *, public: bool) -> str:
    """The origin dfo-apis ID tokens are minted for: `APIS_ID_TOKEN_AUDIENCE`, or else the
    origin of `base_url`.

    Raises:
        ValueError: the setting is no `https` origin, or is unset for the public address,
            whose own origin dfo-apis refuses in a token.
    """
    stated = _setting("APIS_ID_TOKEN_AUDIENCE")
    parts = urlsplit(stated or base_url)
    if (stated and not (parts.scheme == "https" and parts.netloc)) or (public and not stated):
        raise ValueError(
            "APIS_ID_TOKEN_AUDIENCE is dfo-apis' run.app origin, https:// included, "
            "and is required with APIS_PUBLIC_ADDRESS=true"
        )
    return f"{parts.scheme}://{parts.netloc}"


def _access_headers(*, public: bool) -> dict[str, str]:
    """The Cloudflare Access service token's headers, empty where none is set.

    Raises:
        ValueError: half of the token is set, it is set without `APIS_PUBLIC_ADDRESS`, or it
            holds a character no header takes. The message never holds the value, which an
            HTTP client's own refusal of it would.
    """
    client_id = _setting("APIS_ACCESS_CLIENT_ID")
    secret = _setting("APIS_ACCESS_CLIENT_SECRET")
    if not client_id and not secret:
        return {}
    if not (client_id and secret and public):
        raise ValueError(
            "APIS_ACCESS_CLIENT_ID and APIS_ACCESS_CLIENT_SECRET are set together, "
            "and only with APIS_PUBLIC_ADDRESS=true"
        )
    for name, value in (
        ("APIS_ACCESS_CLIENT_ID", client_id),
        ("APIS_ACCESS_CLIENT_SECRET", secret),
    ):
        if not (value.isascii() and value.isprintable()):
            raise ValueError(f"{name} holds a character that no HTTP header takes")
    return {ACCESS_ID_HEADER: client_id, ACCESS_SECRET_HEADER: secret}


def apis_auth_provider(*, base_url: str) -> AuthProvider:
    """The credential hook for a client calling dfo-apis at `base_url`: on Cloud Run an
    `IdTokenProvider`, for `APIS_ID_TOKEN_AUDIENCE` or else the origin of `base_url`, with
    the public address's headers where `APIS_PUBLIC_ADDRESS` is `true`; elsewhere a
    provider adding no header.

    Raises:
        ValueError: a setting is wrong or missing (`_public_address`, `_audience`,
            `_access_headers`).
    """
    if not (os.environ.get("K_SERVICE") or os.environ.get("CLOUD_RUN_JOB")):
        return _no_token
    public = _public_address()
    minted = IdTokenProvider(audience=_audience(base_url, public=public))
    access = _access_headers(public=public)
    if not public:
        return minted

    async def at_public_address() -> Mapping[str, str]:
        auth = await minted()
        return {**auth, **service_token_headers(auth), **access}

    return at_public_address
