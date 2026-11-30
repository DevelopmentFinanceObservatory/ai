"""The Skills over MCP extension (SEP-2640, `io.modelcontextprotocol/skills`).

`SkillsExtension` answers two methods from apis' Skills API:

- `skills/list` reads `GET /api/skills` once and returns each advertised
  skill (`SkillSummary.advertised`), the ones `skills_resources.SkillsProvider`
  lists, as SEP-2640 entries. A host that keeps every listed skill in its
  model's context holds only these. The list door carries no `SKILL.md`, so
  the listing also reads each advertised skill's door, concurrently.
- `skills/get` takes a skill's `skill://{id}/SKILL.md` URI, reads the skill
  door, and returns that skill's entry under `skill`. It serves any skill by
  id.

Every entry's `frontmatter` is the skill door's `SKILL.md` parsed as FastMCP's
`Client.read_skill` parses it (`skill_md_frontmatter`), on both methods and in
the `get_skill` tool's structured result, so `version: 1.10` reads `1.1` on
each of them. The `skill://{id}/SKILL.md` resource reads the resources door,
which serves the same Skills API index as the skill door, so an entry and the
file a client reads against it agree when both reads meet one index
generation. A client that holds an entry for its `ttlMs` can read a newer
`SKILL.md` after the index refreshes, and `read_skill` then refuses the file
against the held entry's digest or front matter until it fetches the entry
again.

Both results carry `resultType: "complete"`, `ttlMs`, the shortest
`Cache-Control: max-age` among the doors read, in milliseconds, and
`cacheScope: "public"`, since the catalogue is the same for every caller.
Files are read with ordinary `resources/read` against `SkillsProvider`, so the
digests a host checks are the Skills API's own. `settings()` is empty, so
`directoryRead` is not offered.

On `skills/get` a malformed URI or an unknown skill fails with `-32602`, and
every other failure, an unmounted Skills API or an index still building among
them, with `-32603`. Every `skills/list` failure is `-32603`. Each message
reads `<code>: <prose>`, the refusal's code and the prose
`skills_resources.refusal_prose` writes, the form the skill resources' errors
and the registering server's own extension errors take.

Each `skills/get` writes one `skill.read` line (`data_mcp.skill_read_log`).

A mounted server's extensions do not reach the server that mounts it, so the
server an outside client connects to registers this one. `guard` wraps each
handler as that server needs.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from typing import Any, NoReturn, override

from fastmcp.server.extensions import ExtensionRequestHandler, MethodBinding, ServerExtension
from mcp.server.context import ServerRequestContext
from mcp.shared.exceptions import MCPError
from mcp_types import INTERNAL_ERROR, INVALID_PARAMS, RequestParams

from data_mcp.skill_read_log import log_skill_read
from data_mcp.skills_client import (
    SKILL_MAIN_FILE,
    Cacheable,
    Skill,
    SkillReadRefused,
    advertised_skills,
    fetch_skill,
    fetch_skill_list,
    skill_entry,
)
from data_mcp.skills_resources import parse_skill_uri, refusal_prose
from data_mcp.tool_errors import ToolErrorCode

logger = logging.getLogger(__name__)

SKILLS_EXTENSION_ID = "io.modelcontextprotocol/skills"
SKILLS_LIST_METHOD = "skills/list"
SKILLS_GET_METHOD = "skills/get"

# Refusals the caller caused by what it sent, which SEP-2640 answers `-32602`.
_INVALID_PARAMS_CODES = frozenset({ToolErrorCode.REQUEST_INVALID, ToolErrorCode.SKILL_NOT_FOUND})

# How many skill doors `skills/list` reads at once.
_DOOR_READS_AT_ONCE = 8

# The (skill id, refusal code) pairs `skills/list` has warned of in this process.
_warned_door_refusals: set[tuple[str, str]] = set()

type HandlerGuard = Callable[[str, ExtensionRequestHandler], ExtensionRequestHandler]


class SkillsListParams(RequestParams):
    """`skills/list` params: none beyond `_meta`, since the catalogue fits one page."""


class SkillsGetParams(RequestParams):
    """`skills/get` params: the skill's `SKILL.md` URI."""

    uri: str


class SkillsExtension(ServerExtension):
    """Serves `skills/list` and `skills/get` over the Skills API.

    `guard`, given a method name and its handler, returns the handler the
    server binds, so the registering server can wrap each in its own
    admission, deadline and span. Without one the handlers run bare.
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
    door_slots = asyncio.Semaphore(_DOOR_READS_AT_ONCE)
    outcomes = await asyncio.gather(
        *(_listed_skill(skill.id, door_slots) for skill in advertised_skills(catalogue.value)),
        return_exceptions=True,
    )
    # `gather` returns only after every door read has finished, so a failure
    # that is not a refusal leaves no read running.
    listed: list[Cacheable[Skill]] = []
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is not None:
            listed.append(outcome)
    return _complete(
        min([catalogue.max_age_s, *(skill.max_age_s for skill in listed)]),
        skills=[skill_entry(skill.value) for skill in listed],
    )


async def _listed_skill(skill_id: str, door_slots: asyncio.Semaphore) -> Cacheable[Skill] | None:
    """An advertised skill's door, or `None` when it refuses.

    A skill whose door refuses is left out of the listing, so one broken skill
    does not hide the rest. The first refusal of each (skill id, code) in the
    process warns.
    """
    async with door_slots:
        try:
            return await fetch_skill(skill_id)
        except SkillReadRefused as refused:
            code = str(refused.refusal.code)
            if (skill_id, code) not in _warned_door_refusals:
                _warned_door_refusals.add((skill_id, code))
                logger.warning(
                    "skills/list: the door of advertised skill %s refused with %s, "
                    "so the skill is left out",
                    skill_id,
                    code,
                )
            return None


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
    log_skill_read(
        via="extension", kind="load", outcome="ok", skill_id=skill.value.id, path=SKILL_MAIN_FILE
    )
    return _complete(skill.max_age_s, skill=skill_entry(skill.value))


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
