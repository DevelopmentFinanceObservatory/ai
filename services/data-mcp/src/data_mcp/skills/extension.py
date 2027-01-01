"""The Skills over MCP extension (SEP-2640, `io.modelcontextprotocol/skills`).

A host may keep every listed skill in its model's context, so `skills/list` names only the
advertised ones, and `skills/get` serves any skill by id. `cacheScope` is `"public"`, since the
catalogue is the same for every caller.

Front matter is parsed as FastMCP's `Client.read_skill` parses it, so `version: 1.10` reads `1.1`. A
client that keeps an entry for its `ttlMs` can read a newer `SKILL.md` after the index refreshes,
and `read_skill` refuses that file until the client fetches the entry again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NoReturn, override

from fastmcp.server.extensions import ExtensionRequestHandler, MethodBinding, ServerExtension
from mcp.server.context import ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp_types import INTERNAL_ERROR, INVALID_PARAMS, RequestParams

from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.skills.client import (
    SKILL_MAIN_FILE,
    SkillReadRefused,
    UnreadableSkillEntryError,
    entry_refusal,
    fetch_skill,
    fetch_skill_list,
    listed_skills,
    skill_entry,
    warn_entry_unreadable,
)
from data_mcp.skills.read_log import log_skill_read
from data_mcp.skills.resources import parse_skill_uri, refusal_prose

SKILLS_EXTENSION_ID = "io.modelcontextprotocol/skills"
SKILLS_LIST_METHOD = "skills/list"
SKILLS_GET_METHOD = "skills/get"

# Refusals the caller caused by what it sent, which SEP-2640 answers `-32602`.
_INVALID_PARAMS_CODES = frozenset({ToolErrorCode.REQUEST_INVALID, ToolErrorCode.SKILL_NOT_FOUND})

type HandlerGuard = Callable[[str, ExtensionRequestHandler], ExtensionRequestHandler]


class SkillsListParams(RequestParams):
    """None beyond `_meta`, since the catalogue fits one page."""


class SkillsGetParams(RequestParams):
    """The skill's `SKILL.md` URI."""

    uri: str


class SkillsExtension(ServerExtension):
    """`guard` wraps each handler, so the registering server can add its admission, deadline and
    span. Without one the handlers run bare.
    """

    identifier = SKILLS_EXTENSION_ID

    def __init__(self, *, guard: HandlerGuard | None = None) -> None:
        self._guard = guard

    @override
    def methods(self) -> Sequence[MethodBinding]:
        bindings = (
            (SKILLS_LIST_METHOD, SkillsListParams, _skills_list),
            (SKILLS_GET_METHOD, SkillsGetParams, _skills_get),
        )
        return [
            MethodBinding(
                method=method,
                params_type=params_type,
                handler=self._guard(method, handler) if self._guard else handler,
            )
            for method, params_type, handler in bindings
        ]


async def _skills_list(
    _ctx: ServerRequestContext[Any, Any], _params: SkillsListParams
) -> dict[str, Any]:
    try:
        catalogue = await fetch_skill_list()
    except SkillReadRefused as refused:
        _fail(refused, skill_id="", caller_fault=False)
    entries = [entry for _, entry in listed_skills(catalogue.value)]
    return _complete(catalogue.max_age_s, skills=entries)


async def _skills_get(
    _ctx: ServerRequestContext[Any, Any], params: SkillsGetParams
) -> dict[str, Any]:
    parsed = parse_skill_uri(params.uri)
    if parsed is None or parsed[1] != SKILL_MAIN_FILE:
        log_skill_read(
            via="extension",
            kind="load",
            outcome=ToolErrorCode.REQUEST_INVALID,
            skill_id=None,
            path=None,
        )
        raise MCPError(
            code=INVALID_PARAMS,
            message=(
                f"{ToolErrorCode.REQUEST_INVALID}: {params.uri!r} is not a skill URI; "
                f"skills/get takes skill://{{id}}/{SKILL_MAIN_FILE} for any skill id."
            ),
        )
    skill_id = parsed[0]
    try:
        skill = await fetch_skill(skill_id)
    except SkillReadRefused as refused:
        log_skill_read(
            via="extension",
            kind="load",
            outcome=refused.refusal.code,
            skill_id=None,
            path=None,
        )
        _fail(refused, skill_id=skill_id)
    try:
        entry = skill_entry(skill.value)
    except UnreadableSkillEntryError as unreadable:
        warn_entry_unreadable("skills/get", skill_id, unreadable, outcome="it refuses the read")
        refused = entry_refusal(skill_id, unreadable)
        # The Skills API served the skill, so its id is confirmed.
        log_skill_read(
            via="extension",
            kind="load",
            outcome=refused.refusal.code,
            skill_id=skill.value.id,
            path=None,
        )
        _fail(refused, skill_id=skill_id)
    log_skill_read(
        via="extension", kind="load", outcome="ok", skill_id=skill.value.id, path=SKILL_MAIN_FILE
    )
    return _complete(skill.max_age_s, skill=entry)


def _complete(max_age_s: int, **result: Any) -> dict[str, Any]:
    return {
        "resultType": "complete",
        **result,
        "ttlMs": max_age_s * 1000,
        "cacheScope": "public",
    }


def _fail(refused: SkillReadRefused, *, skill_id: str, caller_fault: bool = True) -> NoReturn:
    invalid_params = caller_fault and refused.refusal.code in _INVALID_PARAMS_CODES
    code = INVALID_PARAMS if invalid_params else INTERNAL_ERROR
    prose = refusal_prose(refused, skill_id=skill_id)
    raise MCPError(code=code, message=f"{refused.refusal.code}: {prose}") from None
