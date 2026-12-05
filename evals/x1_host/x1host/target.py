"""Which servers the eval may call, and the bearer deployed dev needs.

Production is out of scope: an endpoint on developmentfinance.org, or with "prod"
in it, is refused. A deployed dev endpoint (`*.run.app`) gets `Authorization:
Bearer` with `MCP_API_TOKEN` from the environment or dfo-ai's `.env`, read at
connect time and kept out of every trace and manifest.
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlsplit

DEV_BASE_URL = "https://dfo-dev-ai-41292283861.northamerica-northeast1.run.app"
TOKEN_VAR = "MCP_API_TOKEN"
ENV_FILE = Path(__file__).resolve().parents[3] / ".env"

# Each arm's path on a harness: today's seven tools, and the prototype's mount.
ARM_PATHS = {"seven": "/mcp/", "plan": "/mcp/x1/"}


class EndpointRefusedError(SystemExit):
    """An endpoint the eval must not call."""


def check_endpoint(endpoint: str) -> None:
    """Refuse a production endpoint.

    Raises:
        EndpointRefusedError: `endpoint` is on developmentfinance.org or names prod.
    """
    host = (urlsplit(endpoint).hostname or "").lower()
    production = host == "developmentfinance.org" or host.endswith(".developmentfinance.org")
    if production or "prod" in endpoint.lower():
        raise EndpointRefusedError(f"refusing {endpoint}: production is out of scope")


def arm_endpoint(base_url: str, arm: str) -> str:
    """The MCP endpoint of `arm` on the harness at `base_url`."""
    endpoint = base_url.rstrip("/") + ARM_PATHS[arm]
    check_endpoint(endpoint)
    return endpoint


def _token_from(path: Path) -> str | None:
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        name, _, value = line.partition("=")
        if name.strip() == TOKEN_VAR:
            return value.strip().strip('"').strip("'")
    return None


def auth_headers(endpoint: str) -> dict[str, str]:
    """The bearer header for a deployed dev endpoint; nothing for any other."""
    host = (urlsplit(endpoint).hostname or "").lower()
    if not host.endswith(".run.app"):
        return {}
    token = os.environ.get(TOKEN_VAR) or _token_from(ENV_FILE)
    if not token:
        raise SystemExit(f"{endpoint} needs {TOKEN_VAR} in the environment or dfo-ai's .env")
    return {"Authorization": f"Bearer {token}"}
