"""Reads and refreshes of frames stored by the version 1 Datasets service."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, Protocol

import httpx2

from common.apis.errors import SNAPSHOT_NOT_FOUND, LiveApisError
from common.apis.models import Current, Moved, Pending, RefreshResult, RenderingName
from common.apis.parsers import invalid, json_object, rendering_name, required_frame, segment, text

if TYPE_CHECKING:
    from common.apis.client import LiveApisClient

_VERSION_DEFINITION_PATH = "/api/datasets/{spec_id}/{content_version}/definition"
_RENDERING_NAME_PATH = "/api/datasets/{spec_id}/renderings/{frame_version}"
_REFRESH_PATH = "/api/datasets/frames/refresh"


def _number(value: object) -> float | None:
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


class _Send(Protocol):
    async def __call__(
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        json: Any | None = None,
    ) -> httpx2.Response: ...


class LegacyDatasetsClient:
    """Version 1 frame operations over the shared authenticated transport."""

    def __init__(self, send: _Send, *, live_headers: Callable[[], Mapping[str, str]]) -> None:
        self._send = send
        self._live_headers = live_headers

    async def refresh_frame(self, *, spec_id: str, content_version: str) -> RefreshResult:
        """Whether the dataset frame named is current, and if not, what is.

        Raises:
            LiveApisError: `frame_not_refreshable` for a derived frame,
                `rendering_not_recorded` for a collapsed frame with no recorded groupby,
                `refresh_not_permitted` for a rejected principal, and
                `snapshot_not_found` or `spec_not_found` for an unknown frame.
        """
        response = await self._send(
            "POST",
            _REFRESH_PATH,
            headers=self._live_headers(),
            json={"spec_id": spec_id, "content_version": content_version},
        )
        body = json_object(response, "refresh answer")
        match body.get("status"):
            case "current":
                return Current(required_frame(response, body.get("frame"), "refresh answer"))
            case "moved":
                return Moved(required_frame(response, body.get("frame"), "refresh answer"))
            case "pending":
                operation_id = text(body.get("operation_id"))
                retry_after = _number(body.get("retry_after_s"))
                if operation_id is None or retry_after is None:
                    raise invalid(response, "refresh answer")
                return Pending(operation_id=operation_id, retry_after_s=retry_after)
        raise invalid(response, "refresh answer")

    async def read_version_definition(
        self, *, spec_id: str, content_version: str
    ) -> dict[str, Any]:
        """The definition a stored dataset version was minted under, read from the
        version's own route (`GET /api/datasets/{spec_id}/{content_version}/definition`),
        which answers `{schema_version, spec_id, content_version, definition}` and returns
        the `definition`: `{schema_version, spec_id, identity}`, its `spec_id` the id the
        version was minted under. The route reads the stored version alone, so the call
        starts no work on apis and lists no artifact.

        Raises:
            LiveApisError: apis refused the call, `snapshot_not_found` or `spec_not_found`
                for a version it does not hold and `snapshot_revoked` for one taken down
                included, or answered a body outside the contract (`response_invalid`).
        """
        path = _VERSION_DEFINITION_PATH.format(
            spec_id=segment(spec_id), content_version=segment(content_version)
        )
        response = await self._send("GET", path)
        definition = json_object(response, "version definition").get("definition")
        if not isinstance(definition, dict) or not isinstance(definition.get("identity"), dict):
            raise invalid(response, "version definition")
        return definition

    async def read_rendering_name(
        self, *, spec_id: str, frame_version: str
    ) -> RenderingName | None:
        """The row naming the frame `{spec_id, frame_version}`, or `None` when no mint named
        it and it is no stored version's own pair (`snapshot_not_found`).

        Raises:
            LiveApisError: apis refused the call, `snapshot_revoked` for a pair whose
                dataset version is taken down and `artifact_expired` for a name whose file
                aged out or was replaced included, or answered a body outside the contract
                (`response_invalid`).
        """
        path = _RENDERING_NAME_PATH.format(
            spec_id=segment(spec_id), frame_version=segment(frame_version)
        )
        try:
            response = await self._send("GET", path)
        except LiveApisError as exc:
            if exc.code == SNAPSHOT_NOT_FOUND:
                return None
            raise
        name = rendering_name(json_object(response, "rendering name"))
        if name is None:
            raise invalid(response, "rendering name")
        return name


def legacy_datasets(client: LiveApisClient) -> LegacyDatasetsClient:
    """Bind rollback operations to the client's transport and live refresh grant."""
    return LegacyDatasetsClient(client._send, live_headers=client._live_headers)
