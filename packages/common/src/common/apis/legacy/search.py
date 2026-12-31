"""Public and first-party Search operations used during rollback."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from common.apis.client import LiveApisClient, parse_stated_scopes
from common.apis.models import StatedScopeReading
from common.apis.parsers import invalid, json_object
from common.apis.scope_names import scope_axis, scope_option

_SCOPE = "/api/search/stated-scope"
_FIRST_PARTY_SCOPE = "/api/search/stated-scope-read"
_CAPABILITIES = "/api/search/capabilities"


async def read_legacy_stated_scopes(
    client: LiveApisClient, *, texts: Sequence[str], first_party: bool = False
) -> tuple[StatedScopeReading, ...]:
    """Read each text in order using the rollback route's existing credentials,
    each scope axis and option under its `/v2` name."""
    response = await client._send(
        "POST",
        _FIRST_PARTY_SCOPE if first_party else _SCOPE,
        headers=client._datasets_headers() if first_party else None,
        json={"texts": list(texts)},
    )
    return tuple(
        replace(
            reading,
            entries=tuple(
                replace(entry, axis=scope_axis(entry.axis), option_id=scope_option(entry.option_id))
                for entry in reading.entries
            ),
            mentions=tuple(map(scope_option, reading.mentions)),
        )
        for reading in parse_stated_scopes(response, count=len(texts))
    )


async def read_legacy_search_doors(client: LiveApisClient) -> frozenset[str]:
    """Read the names Search's capabilities document lists as live."""
    response = await client._send("GET", _CAPABILITIES)
    doors = json_object(response, "search capabilities document").get("doors")
    if not isinstance(doors, list) or not all(
        isinstance(door, dict) and isinstance(door.get("name"), str) for door in doors
    ):
        raise invalid(response, "search capabilities document")
    return frozenset(door["name"] for door in doors if door.get("live") is True)
