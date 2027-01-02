"""The process-wide upstream client shared by every data-mcp tool.

Built on first use, because the harness runs this server in its process and never calls
`data_mcp.server.main()`. The default reads `Settings()` as it builds, so after `set_client(None)`
the next client uses the environment in force then, whatever `data_mcp.settings.settings` has
cached.
"""

from __future__ import annotations

from common.apis.auth import apis_auth_provider
from common.service.holder import Holder

from data_mcp.settings import Settings
from data_mcp.upstream.client import UpstreamClient


def build_client(settings: Settings) -> UpstreamClient:
    return UpstreamClient(
        settings=settings, auth=apis_auth_provider(base_url=settings.dfo_apis_url)
    )


def _default_client() -> UpstreamClient:
    return build_client(Settings())


_holder: Holder[UpstreamClient] = Holder(default_factory=_default_client)


def get_client() -> UpstreamClient:
    return _holder.get()


def set_client(client: UpstreamClient | None) -> None:
    _holder.set(client)


async def aclose_client() -> None:
    await _holder.aclose()
