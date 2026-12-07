"""The process-wide upstream client shared by every data-mcp tool.

Built lazily on first use: the deployed topology runs data-mcp's FastMCP
server in the harness's process and never calls `data_mcp.server.main()`, so nothing would
otherwise wire a client. `set_client()` (tests, and `main()` for a
standalone data-mcp run) preempts the lazy default. `aclose_client()` is
called from `server.py`'s lifespan on shutdown.

The lazy default reads `Settings()` when it builds, so the client and the settings it
holds share one lifecycle: after `set_client(None)`, the next `get_client()` builds at
the environment in force then, whatever `data_mcp.settings.settings` has cached.
"""

from __future__ import annotations

from common.apis.auth import apis_auth_provider
from common.service.holder import Holder

from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient


def build_client(settings: Settings) -> UpstreamClient:
    """The upstream client the deployed service uses: `settings`' dfo-apis, with its ID token."""
    return UpstreamClient(
        settings=settings, auth=apis_auth_provider(base_url=settings.dfo_apis_url)
    )


def _default_client() -> UpstreamClient:
    return build_client(Settings())


_holder: Holder[UpstreamClient] = Holder(default_factory=_default_client)


def get_client() -> UpstreamClient:
    """Return the process-wide upstream client, building it lazily if needed."""
    return _holder.get()


def set_client(client: UpstreamClient | None) -> None:
    """Set (or clear) the upstream client tools call, preempting the lazy default."""
    _holder.set(client)


async def aclose_client() -> None:
    """Close the upstream client, if one was ever set.

    Called from `server.py`'s lifespan on shutdown.
    """
    await _holder.aclose()
