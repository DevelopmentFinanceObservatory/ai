"""Move facts from legacy analysis manifests and dataset snapshots."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from common.apis.move_facts import MoveFacts
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.service.call_limit import current_call_deadline
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.errors import UpstreamError
from pydantic import ValidationError

from harness.public_mcp.tools.steps.run import FrameNotHeld

logger = logging.getLogger(__name__)

# dfo-apis' snapshot of one dataset version, which states the move facts of each file
# it lists and, when they agree, of the version.
SNAPSHOT_ROUTE = "/api/datasets/{id}/{content_version}"
# dfo-apis' manifest of one derived frame, which states the move facts the analysis
# answer that computed it stated, `null` when none did.
DERIVED_ROUTE = "/api/datasets/derived/{ops_id}/{ocv}"


async def read_derived_facts(spec_id: str, content_version: str) -> MoveFacts | FrameNotHeld | None:
    """Read the move facts the analysis runner stored under an `ops_` frame."""
    payload = await _manifest(
        f"/api/datasets/derived/{spec_id}/{content_version}", route=DERIVED_ROUTE
    )
    if isinstance(payload, FrameNotHeld):
        return payload
    return _facts(_member(payload, "move_facts"), pair=(spec_id, content_version))


async def read_spec_facts(
    spec_id: str, content_version: str, read: RecordVerdict
) -> MoveFacts | FrameNotHeld | None:
    """Read the facts of a v1 rendering from the file its mint record names."""
    if read.verdict is Verdict.SEND_AS_GIVEN:
        # Neither the store nor dfo-apis names the pair, so every verb sends it to
        # dfo-apis as given (`analysis_mcp.runner.legacy.tree.root_node`), which reads it or
        # refuses it as not held. The read here asks dfo-apis the same question.
        payload = await _manifest(
            f"/api/datasets/{spec_id}/{content_version}", route=SNAPSHOT_ROUTE
        )
        return payload if isinstance(payload, FrameNotHeld) else None
    # Only a record that reads (`Verdict.READ`) states a frame's rows.
    stated = read.stated
    if stated is None or (digest := stated.record.artifact_digest) is None:
        return None
    held = stated.record.dataset
    payload = await _manifest(
        f"/api/datasets/{held.spec_id}/{held.content_version}", route=SNAPSHOT_ROUTE
    )
    # A verb sent this pair on `/mcp` rebuilds a lost version through its record
    # (`analysis_mcp.server`'s `rebuild_lost_frames`), so a version dfo-apis no longer
    # holds leaves the facts unread, and the frame is no less held.
    if payload is None or isinstance(payload, FrameNotHeld):
        return None
    return _facts(_file_facts(payload, digest), pair=(held.spec_id, held.content_version))


async def _manifest(path: str, *, route: str) -> Mapping[str, Any] | FrameNotHeld | None:
    """The JSON object dfo-apis answers `path` with, `FrameNotHeld` when it answers 404,
    `None` with one warning when it cannot be read."""
    try:
        response = await client_holder.get_client().request(
            "GET", path, route=route, deadline=current_call_deadline()
        )
        payload = response.json()
    except UpstreamError as exc:
        if exc.status == HTTPStatus.NOT_FOUND:
            return FrameNotHeld()
        logger.warning("move facts at %s unread: %s", path, exc)
        return None
    except ValueError as exc:
        logger.warning("move facts at %s unread: %s", path, exc)
        return None
    return payload if isinstance(payload, dict) else None


def _member(payload: Mapping[str, Any] | None, key: str) -> Any:
    return None if payload is None else payload.get(key)


def _file_facts(payload: Mapping[str, Any] | None, digest: str) -> Any:
    """The `move_facts` the snapshot's `artifacts[]` entry of the file `digest` names
    states, `None` when no entry names it or it states none."""
    for entry in _member(payload, "artifacts") or ():
        if isinstance(entry, dict) and entry.get("artifact_digest") == digest:
            return entry.get("move_facts")
    return None


def _facts(stated: Any, *, pair: tuple[str, str]) -> MoveFacts | None:
    """`stated` as `MoveFacts`, `None` for none or, with one warning, for facts outside
    the contract."""
    if stated is None:
        return None
    try:
        return MoveFacts.model_validate(stated)
    except ValidationError:
        logger.warning("move facts of %s/%s outside the contract", *pair)
        return None
