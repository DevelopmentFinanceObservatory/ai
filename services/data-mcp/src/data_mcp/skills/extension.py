"""The Skills over MCP extension (SEP-2640, `io.modelcontextprotocol/skills`).

`SkillsExtension` answers two methods from apis' Skills API:

- `skills/list` reads `GET /api/skills` once and returns each skill
  `data_mcp.skills.client.listed_skills` names, as SEP-2640 entries: advertised
  (`SkillSummary.advertised`) and with an entry `listed_skill_entry` builds that
  FastMCP's `MCPSkill` accepts. `data_mcp.skills.resources.SkillsProvider` lists the same set. A host that
  keeps every listed skill in its model's context holds only these. Each
  entry's front matter is the list entry's `frontmatter_text` parsed by
  `listed_skill_entry`, which leaves out a skill FastMCP's `Client.list_skills`
  could not validate, since that client refuses the whole list over one such
  entry.
- `skills/get` takes a skill's `skill://{id}/SKILL.md` URI, reads the skill
  door, and returns that skill's entry under `skill`. It serves any skill by
  id.

Every entry's `frontmatter` is `SKILL.md`'s front matter parsed as FastMCP's
`Client.read_skill` parses it, on both methods and in the `get_skill` tool's
structured result, so `version: 1.10` reads `1.1` on each of them.
`skills/get` and `get_skill` cut the front matter block from the skill door's
file (`skill_entry`) and `skills/list` take the list door's (`listed_skill_entry`).
A skill whose entry FastMCP's `MCPSkill` refuses is left out of
`skills/list` and `resources/list`, and `skills/get` fails for it with `-32603` and
`upstream_error`; the `get_skill` tool still returns its text, without structured
content. The `skill://{id}/SKILL.md` resource reads the
resources door, which serves the same Skills API index as the list and skill
doors, so an entry and the file a client reads against it agree when both
reads meet one index generation. A client that holds an entry for its `ttlMs` can read a newer
`SKILL.md` after the index refreshes, and `read_skill` then refuses the file
against the held entry's digest or front matter until it fetches the entry
again.

Each method makes one Skills API read. Both results carry
`resultType: "complete"`, `ttlMs`, that door's `Cache-Control: max-age` in
milliseconds, and `cacheScope: "public"`, since the catalogue is the same for
every caller.
Files are read with ordinary `resources/read` against `SkillsProvider`, so the
digests a host checks are the Skills API's own. `settings()` is empty, so
`directoryRead` is not offered.

On `skills/get` a malformed URI or an unknown skill fails with `-32602`, and
every other failure, an unmounted Skills API or an index still building among
them, with `-32603`. Every `skills/list` failure is `-32603`. Each message
reads `<code>: <prose>`, the refusal's code and the prose
`data_mcp.skills.resources.refusal_prose` writes, the form the skill resources' errors
and the registering server's own extension errors take.

Each `skills/get` writes one `skill.read` line (`data_mcp.skills.read_log`).

A mounted server's extensions do not reach the server that mounts it, so the
server an outside client connects to registers this one. `guard` wraps each
handler as that server needs.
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
