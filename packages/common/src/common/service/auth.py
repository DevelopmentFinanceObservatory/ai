"""Bearer-token auth for the MCP servers served over HTTP.

The policy is resolved once per process. Without `MCP_API_TOKEN` a random token is minted and
required, so an unconfigured deployment is locked. Only `MCP_AUTH_DISABLED=true` opens the gate.

fastmcp fixes the route table by the presence of `auth` when the app is built, and rejects a request
with no `Authorization` header before any verifier runs. So the gate is set before `.http_app()` or
`.run()`. The servers are built at import time with a verifier that rejects every token until the
policy is resolved, so a path that skips `apply_gate` locks the server.
"""

from __future__ import annotations

import logging
import os
import secrets
from typing import TYPE_CHECKING

from fastmcp.server.auth import AccessToken, TokenVerifier

if TYPE_CHECKING:
    from fastmcp import FastMCP

logger = logging.getLogger(__name__)

# One shared bearer authenticates the deployment's token and no individual caller.
_CLIENT_ID = "mcp-mount"


class _Policy:
    def __init__(self) -> None:
        self.resolved = False
        self.disabled = False
        self.token: str | None = None

    def resolve(self, *, token: str | None, disabled: bool) -> None:
        """First caller wins, and a later call with other values changes nothing."""
        if self.resolved:
            return
        self.disabled = disabled
        if disabled:
            logger.error("MCP_AUTH_DISABLED is set: the MCP servers require no bearer token.")
        else:
            if token is None and os.environ.get("K_SERVICE"):
                logger.warning(
                    "MCP_API_TOKEN is unset on a Cloud Run instance (K_SERVICE=%s); "
                    "minting an ephemeral token reachable only from inside this "
                    "process. Set MCP_API_TOKEN to a known value for an external "
                    "caller to reach the MCP servers.",
                    os.environ["K_SERVICE"],
                )
            self.token = token or secrets.token_urlsafe(32)
        self.resolved = True

    def reset(self) -> None:
        self.resolved = False
        self.disabled = False
        self.token = None


_policy = _Policy()


def bearer_token() -> str | None:
    """`None` when the gate is disabled, and when it is not yet resolved."""
    return _policy.token if _policy.resolved and not _policy.disabled else None


def apply_gate(mcp: FastMCP, *, token: str | None, disabled: bool) -> None:
    """Call it before `.http_app()` or `.run()` builds the app, since later calls change no built
    route.

    Always installs a verifier when enabled, because an earlier disabled call set `.auth` to `None`.
    """
    _policy.resolve(token=token, disabled=disabled)
    if _policy.disabled:
        mcp.auth = None
    else:
        mcp.auth = BearerTokenVerifier()


def reset() -> None:
    """For tests, whose whole suite runs in one process."""
    _policy.reset()


class BearerTokenVerifier(TokenVerifier):
    """Compares in constant time. With no `base_url`, a 401 advertises no OAuth discovery."""

    async def verify_token(self, token: str) -> AccessToken | None:
        expected = bearer_token()
        if expected is None or not secrets.compare_digest(token, expected):
            return None
        return AccessToken(token=token, client_id=_CLIENT_ID, scopes=[])
