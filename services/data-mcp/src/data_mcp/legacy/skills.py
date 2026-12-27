"""Skills API readers for deployments that serve guides over HTTP."""

from __future__ import annotations

import re
from typing import Any

import httpx2
from common.mcp.refusal import shape_mismatch_detail, unparsed_detail
from pydantic import BaseModel, ValidationError

from data_mcp.legacy.transport import SKILLS_PREFIX
from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error
from data_mcp.skills.client import (
    _SKILL_TOOL,
    Cacheable,
    Skill,
    SkillFileContent,
    SkillList,
    SkillReadRefused,
)
from data_mcp.upstream.errors import UpstreamError, UpstreamSurfaceUnavailable
from data_mcp.upstream.holder import get_client

_LIST_ROUTE = SKILLS_PREFIX
_SKILL_ROUTE = f"{SKILLS_PREFIX}/{{skill_id}}"
_FILE_ROUTE = f"{SKILLS_PREFIX}/{{skill_id}}/resources/{{path}}"

_UNMOUNTED_DETAIL = "this deployment does not serve the Skills API"

_MAX_AGE = re.compile(r"(?:^|,)\s*max-age\s*=\s*(\d+)\s*(?:,|$)", re.IGNORECASE)


async def fetch_legacy_skill_list() -> Cacheable[SkillList]:
    """Read the catalogue and its cache duration."""
    response = await _get(_LIST_ROUTE, route=_LIST_ROUTE)
    return Cacheable(
        value=_parse(SkillList, _json(response), what="skill list"),
        max_age_s=_max_age_s(response),
    )


async def fetch_legacy_skill(skill_id: str) -> Cacheable[Skill]:
    """Read a skill whose id the caller validated."""
    response = await _get(
        _SKILL_ROUTE.format(skill_id=skill_id), route=_SKILL_ROUTE, skill_id=skill_id
    )
    return Cacheable(
        value=_parse(Skill, _json(response), what="skill"), max_age_s=_max_age_s(response)
    )


async def fetch_legacy_skill_file(skill_id: str, path: str) -> SkillFileContent:
    """Read a skill resource whose id and path the caller validated."""
    response = await _get(
        _FILE_ROUTE.format(skill_id=skill_id, path=path),
        route=_FILE_ROUTE,
        skill_id=skill_id,
        path=path,
    )
    return _parse(SkillFileContent, _json(response), what="skill file")


async def _get(
    url: str, *, route: str, skill_id: str | None = None, path: str | None = None
) -> httpx2.Response:
    try:
        return await get_client().request("GET", url, route=route)
    except UpstreamError as exc:
        raise SkillReadRefused(
            _refusal_from_upstream(exc, skill_id=skill_id, path=path), upstream_code=exc.code
        ) from exc


def _json(response: httpx2.Response) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SkillReadRefused(
            ToolRefusal.upstream_response_unusable(
                detail=unparsed_detail("Skills API response body", exc)
            )
        ) from exc


def _max_age_s(response: httpx2.Response) -> int:
    match = _MAX_AGE.search(response.headers.get("cache-control", ""))
    return int(match[1]) if match else 0


def _parse[M: BaseModel](model: type[M], body: Any, *, what: str) -> M:
    try:
        return model.model_validate(body)
    except ValidationError as exc:
        raise SkillReadRefused(
            ToolRefusal.upstream_response_unusable(
                detail=shape_mismatch_detail(f"{what} response", exc, model)
            )
        ) from exc


def _refusal_from_upstream(
    exc: UpstreamError, *, skill_id: str | None, path: str | None
) -> ToolRefusal:
    """Map a failed Skills API read onto the refusal grammar.

    The Skills API's `skill_not_found` and `skill_resource_not_found` carry
    neither the id nor the path as a field, so the refusal is built with the
    ones this read asked for. An unmounted Skills API arrives as the client's
    `UpstreamSurfaceUnavailable`, confirmed by its `healthz` probe. Every other
    code, `service_unavailable` while the index builds among them, maps as
    any apis refusal does.
    """
    if exc.code == "skill_not_found" and skill_id is not None:
        return ToolRefusal.skill_not_found(
            skill_id=skill_id, trace_id=exc.trace_id, capability_version=exc.capability_version
        )
    if exc.code == "skill_resource_not_found" and skill_id is not None and path is not None:
        return ToolRefusal.skill_resource_not_found(
            skill_id=skill_id,
            path=path,
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        )
    if isinstance(exc, UpstreamSurfaceUnavailable):
        return ToolRefusal.capability_unavailable(
            detail=_UNMOUNTED_DETAIL,
            trace_id=exc.trace_id,
            capability_version=exc.capability_version,
        )
    return from_upstream_error(exc, tool=_SKILL_TOOL)
