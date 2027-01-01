"""Cloud Run ID tokens for calls from this service to dfo-apis.

The token travels in `X-Serverless-Authorization`, which Cloud Run checks before `Authorization` and
strips, so it never collides with an application credential. Behind dfo-apis' public address nothing
in front of it checks that token, so every call also has it in `x-dfo-service-token`.

dfo-apis counts a visitor's `/v2` call under the visitor, and not under this service, only from the
release that has `DFO_PUBLIC_EDGE`, so that release has to serve before `APIS_PUBLIC_ADDRESS` is
turned on.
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

import google.auth
import httpx2
import requests
from google.auth.exceptions import GoogleAuthError
from google.auth.impersonated_credentials import Credentials, IDTokenCredentials
from google.auth.transport.requests import Request

logger = logging.getLogger(__name__)

# The `auth=` hook of every dfo-apis client, called once per call for the headers to add.
type AuthProvider = Callable[[], Awaitable[Mapping[str, str]]]

TOKEN_HEADER = "X-Serverless-Authorization"
SERVICE_TOKEN_HEADER = "x-dfo-service-token"
ACCESS_ID_HEADER = "cf-access-client-id"
ACCESS_SECRET_HEADER = "cf-access-client-secret"
_COMPACT_TOKEN = re.compile(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2}")


def service_token_headers(auth: Mapping[str, str]) -> dict[str, str]:
    scheme, _, token = auth.get(TOKEN_HEADER, "").partition(" ")
    if scheme == "Bearer" and len(token) <= 8192 and _COMPACT_TOKEN.fullmatch(token):
        return {SERVICE_TOKEN_HEADER: token}
    return {}


METADATA_IDENTITY_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity"
)

# Tokens live an hour. An early refresh keeps an expiring one off a request that may queue.
REFRESH_MARGIN_S = 300.0

REFRESH_BACKOFF_S = 15.0

_METADATA_TIMEOUT_S = 5.0
_ERROR_BODY_CHARS = 200


class ApisAuthError(RuntimeError):
    """No usable ID token could be minted. No request was made."""


class IdTokenProvider:
    """Concurrent calls that find the cache stale share one metadata request."""

    def __init__(
        self,
        *,
        audience: str,
        transport: httpx2.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.audience = audience
        self._transport = transport
        self._clock = clock
        self._token: str | None = None
        self._expires_at = 0.0
        self._retry_at = 0.0
        self._lock = asyncio.Lock()

    async def __call__(self) -> Mapping[str, str]:
        """A failed refresh falls back to the cached token until its `exp`. With none unexpired it
        raises `ApisAuthError`: an anonymous request would be refused with a 403 that hides the
        cause.
        """
        if not self._usable():
            async with self._lock:
                if not self._usable():
                    await self._refresh()
        return {TOKEN_HEADER: f"Bearer {self._token}"}

    def _usable(self) -> bool:
        """Before the refresh margin, or inside the back-off after a failed refresh."""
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


class ImpersonatedTokenProvider(IdTokenProvider):
    """The developer's application default credentials need `roles/iam.serviceAccountTokenCreator`
    on `service_account`.
    """

    def __init__(self, *, audience: str, service_account: str) -> None:
        super().__init__(audience=audience)
        self._service_account = service_account

    async def _mint(self) -> tuple[str, float]:
        try:
            token = await asyncio.to_thread(self._impersonated)
        # google-auth lets these `requests` exceptions through for a failed connection, a timeout
        # and a body that is no JSON.
        except (GoogleAuthError, requests.RequestException) as exc:
            logger.error("Minting an ID token of %s failed: %s", self._service_account, exc)
            raise ApisAuthError(
                f"no ID token of the service account APIS_SERVICE_ACCOUNT names: "
                f"{type(exc).__name__}"
            ) from exc
        expires_at = _expiry(token)
        if expires_at is None:
            raise ApisAuthError("Google answered a token with no readable exp")
        return token, expires_at

    def _impersonated(self) -> str:
        scopes = ["https://www.googleapis.com/auth/cloud-platform"]
        source, _ = google.auth.default(scopes=scopes)
        account = Credentials(
            source_credentials=source, target_principal=self._service_account, target_scopes=scopes
        )
        minted = IDTokenCredentials(account, target_audience=self.audience, include_email=True)
        minted.refresh(Request())
        return str(minted.token)


def _expiry(token: str) -> float | None:
    """Read without verifying the signature."""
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


def _on_cloud_run() -> bool:
    return bool(os.environ.get("K_SERVICE") or os.environ.get("CLOUD_RUN_JOB"))


def mints_tokens() -> bool:
    """A Google ID token proves this process's calls without a shared secret."""
    return _on_cloud_run() or bool(_setting("APIS_SERVICE_ACCOUNT"))


def _public_address() -> bool:
    """Raises `ValueError` when the setting is neither `true` nor `false`."""
    value = _setting("APIS_PUBLIC_ADDRESS")
    if value not in ("", "false", "true"):
        raise ValueError("APIS_PUBLIC_ADDRESS is `true` or `false`")
    return value == "true"


def _audience(base_url: str, *, public: bool) -> str:
    """Raises `ValueError` when the setting is no `https` origin, or is unset for the public
    address, whose origin dfo-apis refuses in a token.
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
    """Raises `ValueError` when half of the token is set, it is set without `APIS_PUBLIC_ADDRESS`,
    or a header cannot take it. The message never has the value, which an HTTP client's refusal
    would.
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
    """Raises `ValueError` for a wrong or missing setting, so that it stops startup."""
    if not _on_cloud_run():
        if not (account := _setting("APIS_SERVICE_ACCOUNT")):
            return _no_token
        if not _setting("APIS_ID_TOKEN_AUDIENCE"):
            raise ValueError(
                "APIS_SERVICE_ACCOUNT needs APIS_ID_TOKEN_AUDIENCE, dfo-apis' run.app origin"
            )
        audience = _audience(base_url, public=False)
        logger.info("Calls to dfo-apis carry an ID token of %s for %s", account, audience)
        return ImpersonatedTokenProvider(audience=audience, service_account=account)
    public = _public_address()
    minted = IdTokenProvider(audience=_audience(base_url, public=public))
    access = _access_headers(public=public)
    if not public:
        return minted

    async def at_public_address() -> Mapping[str, str]:
        auth = await minted()
        return {**auth, **service_token_headers(auth), **access}

    return at_public_address
