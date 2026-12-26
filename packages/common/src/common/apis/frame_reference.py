"""Resolve a saved frame to the exact canonical version certified by dfo-apis."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Protocol

import httpx2

from common.apis.components import DATASET_ID, VERSION_ID
from common.apis.errors import RESPONSE_INVALID, LiveApisError
from common.apis.parsers import error_from, invalid, json_object, text
from common.materialisation.frame_ref import FrameRef

DATASET_ROUTE = "/v2/datasets/{dataset_id}"
REFERENCE_ROUTE = "/internal/presentation/datasets/{dataset_id}/versions/{version_id}/reference"
OPS_ID = re.compile(r"ops_[0-9a-f]{32}")
_OLD_VERSION = re.compile(r"ocv_[0-9a-f]{32}")


class _Sender(Protocol):
    async def request(
        self,
        method: str,
        path: str,
        *,
        route: str,
        headers: Mapping[str, str] | None = None,
        retry: bool = True,
    ) -> httpx2.Response: ...


async def read_saved_frame(
    sender: _Sender, frame: FrameRef, *, headers: Mapping[str, str] | None = None
) -> FrameRef:
    """Read the certified canonical pair for the exact saved pair, without redirects."""
    dataset, version = frame.spec_id, frame.content_version
    if not (
        (DATASET_ID.fullmatch(dataset) and VERSION_ID.fullmatch(version))
        or (OPS_ID.fullmatch(dataset) and _OLD_VERSION.fullmatch(version))
    ):
        raise LiveApisError(
            status=None, code=RESPONSE_INVALID, retryable=False, detail="Invalid saved frame pair"
        )
    path = REFERENCE_ROUTE.format(dataset_id=dataset, version_id=version)
    try:
        answer = await sender.request(
            "GET", path, route=REFERENCE_ROUTE, headers=headers, retry=False
        )
    except LiveApisError as exc:
        if exc.status is not None and 300 <= exc.status < 400:
            raise LiveApisError(
                status=exc.status,
                code=RESPONSE_INVALID,
                retryable=False,
                detail="Saved frame references cannot redirect",
            ) from None
        raise
    if answer.is_redirect:
        raise invalid(answer, "saved frame reference")
    if answer.status_code != httpx2.codes.OK:
        if answer.is_success:
            raise invalid(answer, "saved frame reference")
        raise error_from(answer)
    body = json_object(answer, "saved frame reference")
    canonical, pinned = text(body.get("dataset")), text(body.get("version"))
    if (
        body.keys() != {"dataset", "version"}
        or canonical is None
        or pinned is None
        or not DATASET_ID.fullmatch(canonical)
        or not VERSION_ID.fullmatch(pinned)
    ):
        raise invalid(answer, "saved frame reference")
    return FrameRef(spec_id=canonical, content_version=pinned)


def redirected_dataset(origin: httpx2.URL, location: str | None, asked: str) -> str | None:
    """The canonical Spec of one same-origin route 6 redirect."""
    if not location:
        return None
    try:
        target = origin.join(location)
    except (httpx2.InvalidURL, ValueError):
        return None
    canonical = target.path.rsplit("/", 1)[-1]
    if (
        (target.scheme, target.host, target.port) != (origin.scheme, origin.host, origin.port)
        or target.userinfo
        or target.query
        or target.fragment
        or canonical == asked
        or not DATASET_ID.fullmatch(canonical)
        or target.path != DATASET_ROUTE.format(dataset_id=canonical)
    ):
        return None
    return canonical
