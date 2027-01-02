"""Serve the `dfo` skill on `/mcp` beside the Skills API's skills.

The skill is built from the `/mcp` catalogue (`generate.build_skill`) on first use and
kept while the server reads the same catalogue. Every way a client reads a skill answers
the `dfo` id here
and passes any other id to data-mcp, which reads apis' Skills API:

- `describe("skill:dfo")` (`DfoSkillExecutor`, around the executor `describe` runs
  its child calls through) loads `SKILL.md` and lists its other files, each read with
  `describe("skill:dfo/<path>")`.
- `skill://dfo/...` resources (`DfoSkillResources`, a server transform): `resources/list`
  names `skill://dfo/SKILL.md` and `skill://dfo/_manifest` after the Skills API's
  skills, and a read of any `skill://dfo/` path is answered here.
- `skills/list` and `skills/get` (`DfoSkillsExtension`): the list names `dfo` first,
  then the Skills API's advertised skills; `skills/get` answers `dfo`'s entry.

Each read logs one `skill.read` line (`data_mcp.skills.read_log`), as data-mcp's do.

`get_methodology`, data-mcp's `get_skill` as `/mcp` lists it, reads the methodology
guides alone: `MethodologyCalls` refuses it the `dfo` id and names `get_methodology` in
place of `get_skill` in what a guide read through it or through `describe` prints.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import cache
from typing import Any, override

from common.service.logging import JSON_FIELDS
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.skills.client import (
    SKILL_MAIN_FILE,
    Skill,
    check_digest,
    continuation_line,
    offset_refusal,
    page_of,
    skill_entry,
    skill_uri,
    with_closing_line,
)
from data_mcp.skills.extension import (
    SKILLS_GET_METHOD,
    SKILLS_LIST_METHOD,
    HandlerGuard,
    SkillsExtension,
    SkillsGetParams,
    SkillsListParams,
)
from data_mcp.skills.read_log import log_skill_read
from data_mcp.skills.resources import MANIFEST_PATH, parse_skill_uri
from data_mcp.skills.tool import get_skill as data_mcp_get_skill
from fastmcp.exceptions import ResourceError
from fastmcp.resources.base import Resource, ResourceContent, ResourceResult
from fastmcp.server.extensions import ExtensionRequestHandler, MethodBinding
from fastmcp.server.middleware import CallNext, Middleware, MiddlewareContext
from fastmcp.server.transforms import GetResourceNext, Transform
from fastmcp.tools.base import Tool, ToolResult
from fastmcp.utilities.versions import VersionSpec
from jsonschema import Draft202012Validator
from jsonschema.protocols import Validator
from mcp import types as mt
from mcp.server.context import ServerRequestContext
from mcp.types import ResourceLink, TextContent
from pydantic import AnyUrl, BaseModel, PrivateAttr

from harness.public_mcp.catalogue import DESCRIBE, GET_METHODOLOGY, Catalogue
from harness.public_mcp.ops.executor import OpExecutor, OpResult, op_result
from harness.public_mcp.skill.generate import (
    DESCRIPTION,
    MEDIA_TYPE,
    SKILL_ID,
    SkillBundle,
    build_skill,
)
from harness.public_mcp.tools.describe import SKILL_PREFIX

logger = logging.getLogger(__name__)

GET_SKILL = "get_skill"
# The tool name in a call line or pointer data-mcp prints for a skill, `get_skill`
# alone, which `/mcp` lists as `get_methodology`.
_GET_SKILL_NAME = re.compile(r"\bget_skill\b")
# The warning a listing logs when the Skills API advertises a skill with the id `dfo`,
# which the parent's own skill hides from the listing.
SOURCE_SKILL_SHADOWED = "dfo_skill_source_skill_shadowed"
# How long a `skills/get` caller may keep the `dfo` entry.
MAX_AGE_S = 300
_MANIFEST_MEDIA_TYPE = "application/json"

type CatalogueSource = Callable[[], Awaitable[Catalogue]]


class DfoSkill:
    """The `dfo` skill over the catalogue `catalogue` reads, built on first use and
    again when `catalogue` answers a different catalogue, as after a restart of the
    server that reads it."""

    def __init__(self, *, catalogue: CatalogueSource) -> None:
        self._catalogue = catalogue
        self._built: tuple[Catalogue, SkillBundle] | None = None

    async def bundle(self) -> SkillBundle:
        catalogue = await self._catalogue()
        if self._built is None or self._built[0] is not catalogue:
            self._built = (catalogue, build_skill(catalogue))
        return self._built[1]

    async def skill(self) -> Skill:
        """The skill as data-mcp's skill helpers read one."""
        return (await self.bundle()).as_skill()


def is_dfo_call(tool: str, arguments: Mapping[str, Any] | None) -> bool:
    """Whether a call of `tool` with `arguments` reads the `dfo` skill."""
    return tool == GET_SKILL and (arguments or {}).get("skill_id") == SKILL_ID


def _without_source_dfo[T](listed: Sequence[T], *, uri_of: Callable[[T], str]) -> list[T]:
    """`listed` without the entries of a Skills API skill whose id is `dfo`, which the
    parent's own skill hides, so a listing names `skill://dfo/SKILL.md` once. Logs one
    `SOURCE_SKILL_SHADOWED` warning when it drops any."""
    kept = [
        entry
        for entry in listed
        if (parsed := parse_skill_uri(uri_of(entry))) is None or parsed[0] != SKILL_ID
    ]
    if len(kept) < len(listed):
        logger.warning(SOURCE_SKILL_SHADOWED, extra={JSON_FIELDS: {"skill_id": SKILL_ID}})
    return kept


# ----------------------------------------------------------------------------
# get_skill


async def get_dfo_skill(skill: DfoSkill, arguments: Mapping[str, Any]) -> ToolResult:
    """`get_skill`'s answer for the `dfo` skill, as data-mcp's `get_skill` answers a
    skill the Skills API serves: `SKILL.md`'s first page and the other files, or with
    `path` one page of one file."""
    if (refusal := _argument_refusal(arguments)) is not None:
        return to_tool_result(refusal)
    path, offset, digest = (
        arguments.get("path"),
        arguments.get("offset", 0),
        arguments.get("digest"),
    )
    bundle = await skill.bundle()
    if path is not None:
        return _read_file(bundle, path=path, offset=offset, digest=digest)
    if offset > 0 or digest is not None:
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool=GET_SKILL,
                pointer="/path",
                detail=(
                    "offset and digest page a file; pass the path the closing line names, "
                    f'such as path="{SKILL_MAIN_FILE}"'
                ),
            )
        )
    log_skill_read(via="tool", kind="load", outcome="ok", skill_id=SKILL_ID, path=SKILL_MAIN_FILE)
    loaded = bundle.as_skill()
    return ToolResult(
        content=[
            TextContent(type="text", text=_render(bundle)),
            *(
                ResourceLink(
                    type="resource_link",
                    uri=skill_uri(SKILL_ID, file.path),
                    name=file.path,
                    mime_type=file.media_type,
                    size=file.size,
                )
                for file in loaded.other_files
            ),
        ],
        structured_content=skill_entry(loaded),
        is_error=False,
    )


@cache
def _get_skill_validator() -> Validator:
    """A validator of data-mcp's own `get_skill` input schema."""
    return Draft202012Validator(Tool.from_function(data_mcp_get_skill).parameters)


def _argument_refusal(arguments: Mapping[str, Any]) -> ToolRefusal | None:
    error = next(iter(_get_skill_validator().iter_errors(dict(arguments))), None)
    if error is None:
        return None
    pointer = "/" + "/".join(str(part) for part in error.absolute_path)
    return ToolRefusal.request_invalid(tool=GET_SKILL, pointer=pointer, detail=error.message)


def _render(bundle: SkillBundle) -> str:
    """`SKILL.md`'s first page, its closing line when it goes on, then the file list."""
    main = bundle.main
    page = page_of(main.text, 0)
    rendered = page.text
    if page.next_offset is not None:
        rendered = with_closing_line(
            rendered,
            continuation_line(
                skill_id=SKILL_ID,
                path=main.path,
                page=page,
                length=len(main.text),
                digest=main.digest,
            ),
        )
    others = bundle.files[1:]
    if others:
        files = "\n".join(
            [
                f'Files in this skill; read one with describe(ref="{SKILL_PREFIX}{SKILL_ID}/…"):',
                *(f"- {file.path} ({_file_size(file.size)})" for file in others),
            ]
        )
        rendered = with_closing_line(rendered, files)
    return rendered


def _file_size(size: int) -> str:
    return f"{size} B" if size < 1024 else f"{size / 1024:.1f} KB"


def _read_file(bundle: SkillBundle, *, path: str, offset: int, digest: str | None) -> ToolResult:
    kind = "load" if path == SKILL_MAIN_FILE else "file"

    def log(outcome: str, *, logged_path: str | None) -> None:
        if offset == 0:
            log_skill_read(
                via="tool", kind=kind, outcome=outcome, skill_id=SKILL_ID, path=logged_path
            )

    if offset > 0 and digest is None:
        restart = f'get_skill(skill_id="{SKILL_ID}", path="{path}", offset=0)'
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool=GET_SKILL,
                pointer="/digest",
                detail=(
                    "a page past offset 0 needs the digest the previous page's closing line "
                    f"names; make that line's call as written, or read from the start with "
                    f"{restart}"
                ),
            )
        )
    if digest is not None and (malformed := check_digest(digest)) is not None:
        log(malformed.code, logged_path=None)
        return to_tool_result(malformed)
    file = bundle.file(path)
    if file is None:
        refusal = ToolRefusal.skill_resource_not_found(skill_id=SKILL_ID, path=path)
        log(refusal.code, logged_path=None)
        return to_tool_result(refusal)
    if digest is not None and digest != file.digest:
        refusal = ToolRefusal.skill_file_changed(
            skill_id=SKILL_ID, path=path, digest=digest, current_digest=file.digest
        )
        log(refusal.code, logged_path=None)
        return to_tool_result(refusal)
    if (refusal := offset_refusal(offset, path=path, length=len(file.text))) is not None:
        return to_tool_result(refusal)
    log("ok", logged_path=file.path)
    page = page_of(file.text, offset)
    rendered = page.text
    if page.next_offset is not None:
        rendered = with_closing_line(
            rendered,
            continuation_line(
                skill_id=SKILL_ID,
                path=path,
                page=page,
                length=len(file.text),
                digest=file.digest,
            ),
        )
    return ToolResult(
        content=rendered,
        structured_content={
            "uri": skill_uri(SKILL_ID, path),
            "path": path,
            "size": file.size,
            "digest": file.digest,
            "offset": page.offset,
            "next_offset": page.next_offset,
        },
        is_error=False,
    )


class MethodologyCalls(Middleware):
    """`get_methodology` on `/mcp`: a call for the `dfo` id refuses `request_invalid`
    naming `describe("skill:dfo")`, which reads the guide to the tools, and each guide a
    call of `get_methodology`, or of `describe` on a `skill:` reference, returns names
    `get_methodology` wherever data-mcp's result names `get_skill`,
    as does the error a `skill://` read raises for the caller. Every other call passes
    on unchanged."""

    @override
    async def on_call_tool(
        self,
        context: MiddlewareContext[mt.CallToolRequestParams],
        call_next: CallNext[mt.CallToolRequestParams, ToolResult],
    ) -> ToolResult:
        name, arguments = context.message.name, context.message.arguments or {}
        if name == GET_METHODOLOGY and arguments.get("skill_id") == SKILL_ID:
            refused = ToolRefusal.request_invalid(
                tool=GET_SKILL,
                pointer="/skill_id",
                detail=(
                    f'"{SKILL_ID}" is the guide to these tools, which '
                    f'describe(ref="{SKILL_PREFIX}{SKILL_ID}") returns; '
                    "get_methodology returns a methodology guide a search result lists"
                ),
            )
            return _naming_get_methodology(to_tool_result(refused))
        result = await call_next(context)
        ref = arguments.get("ref")
        if name == GET_METHODOLOGY or (
            name == DESCRIBE and isinstance(ref, str) and ref.startswith(SKILL_PREFIX)
        ):
            return _naming_get_methodology(result)
        return result

    @override
    async def on_read_resource(
        self,
        context: MiddlewareContext[mt.ReadResourceRequestParams],
        call_next: CallNext[mt.ReadResourceRequestParams, ResourceResult],
    ) -> ResourceResult:
        try:
            return await call_next(context)
        except ResourceError as exc:
            # An error with a cause is one fastmcp wrapped, which the parent answers
            # with fixed text (`RefuseRaisedErrors`).
            if exc.__cause__ is not None or parse_skill_uri(str(context.message.uri)) is None:
                raise
            raise ResourceError(_GET_SKILL_NAME.sub(GET_METHODOLOGY, str(exc))) from None


def _naming_get_methodology(result: ToolResult) -> ToolResult:
    """`result` with `get_methodology` in place of each `get_skill` its text blocks,
    structured content and `_meta`, where a refusal's envelope sits, name."""
    content = [
        block.model_copy(update={"text": _GET_SKILL_NAME.sub(GET_METHODOLOGY, block.text)})
        if isinstance(block, TextContent)
        else block
        for block in result.content
    ]
    return ToolResult(
        content=content,
        structured_content=_renamed(result.structured_content),
        meta=_renamed(result.meta),
        is_error=result.is_error,
    )


def _renamed(value: Any) -> Any:
    if isinstance(value, str):
        return _GET_SKILL_NAME.sub(GET_METHODOLOGY, value)
    if isinstance(value, Mapping):
        return {key: _renamed(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_renamed(item) for item in value]
    return value


class DfoSkillExecutor:
    """An `OpExecutor` that answers `get_skill` for the `dfo` skill and runs every
    other call on `inner`, so `describe("skill:dfo")` reads the same skill."""

    def __init__(self, *, skill: DfoSkill, inner: OpExecutor) -> None:
        self._skill = skill
        self._inner = inner

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if is_dfo_call(tool, arguments):
            return op_result(tool, await get_dfo_skill(self._skill, arguments))
        return await self._inner.call(tool, arguments)


# ----------------------------------------------------------------------------
# skill:// resources


class _DfoSkillResource(Resource):
    """One `skill://dfo/` path: a file of the skill, its manifest, or a path the skill
    lacks, which refuses when read."""

    path: str
    _skill: DfoSkill = PrivateAttr()

    @override
    async def read(self) -> ResourceResult:
        bundle = await self._skill.bundle()
        if self.path == MANIFEST_PATH:
            log_skill_read(
                via="resource", kind="manifest", outcome="ok", skill_id=SKILL_ID, path=self.path
            )
            return ResourceResult(
                [ResourceContent(_manifest(bundle), mime_type=_MANIFEST_MEDIA_TYPE)]
            )
        kind = "load" if self.path == SKILL_MAIN_FILE else "file"
        file = bundle.file(self.path)
        if file is None:
            code = ToolErrorCode.SKILL_RESOURCE_NOT_FOUND
            log_skill_read(via="resource", kind=kind, outcome=code, skill_id=SKILL_ID, path=None)
            raise ResourceError(
                f"{code}: Skill {SKILL_ID!r} has no file {self.path!r}; "
                f'describe(ref="{SKILL_PREFIX}{SKILL_ID}") lists its files.'
            )
        log_skill_read(via="resource", kind=kind, outcome="ok", skill_id=SKILL_ID, path=file.path)
        return ResourceResult([ResourceContent(file.text, mime_type=MEDIA_TYPE)])


def _manifest(bundle: SkillBundle) -> str:
    """The manifest in FastMCP's shape, as data-mcp's `skill://{id}/_manifest` reads."""
    files = [{"path": f.path, "size": f.size, "hash": f.digest} for f in bundle.files]
    return json.dumps({"skill": SKILL_ID, "files": files}, indent=2)


def _resource(skill: DfoSkill, path: str) -> Resource:
    manifest = path == MANIFEST_PATH
    resource = _DfoSkillResource(
        uri=AnyUrl(skill_uri(SKILL_ID, path)),
        name=f"{SKILL_ID}/{path}",
        description=(
            f"File listing for {SKILL_ID}"
            if manifest
            else DESCRIPTION
            if path == SKILL_MAIN_FILE
            else None
        ),
        mime_type=_MANIFEST_MEDIA_TYPE if manifest else MEDIA_TYPE,
        path=path,
    )
    resource._skill = skill
    return resource


class DfoSkillResources(Transform):
    """Serves `skill://dfo/...` on the server it transforms and lists the skill's
    `SKILL.md` and manifest after every other resource."""

    def __init__(self, *, skill: DfoSkill) -> None:
        self._skill = skill

    @override
    async def list_resources(self, resources: Sequence[Resource]) -> Sequence[Resource]:
        return [
            *_without_source_dfo(resources, uri_of=lambda resource: str(resource.uri)),
            _resource(self._skill, SKILL_MAIN_FILE),
            _resource(self._skill, MANIFEST_PATH),
        ]

    @override
    async def get_resource(
        self, uri: str, call_next: GetResourceNext, *, version: VersionSpec | None = None
    ) -> Resource | None:
        parsed = parse_skill_uri(uri)
        if parsed is None or parsed[0] != SKILL_ID:
            return await call_next(uri, version=version)
        return _resource(self._skill, parsed[1])


# ----------------------------------------------------------------------------
# Skills over MCP


class DfoSkillsExtension(SkillsExtension):
    """data-mcp's `SkillsExtension` with the `dfo` skill: `skills/list` names it first,
    and `skills/get` answers its `SKILL.md` URI. `guard` wraps each routed handler as
    the registering server needs."""

    def __init__(self, *, skill: DfoSkill, guard: HandlerGuard) -> None:
        super().__init__()
        self._skill = skill
        self._routed_guard = guard

    @override
    def methods(self) -> Sequence[MethodBinding]:
        routes = {SKILLS_LIST_METHOD: self._list, SKILLS_GET_METHOD: self._get}
        return [
            MethodBinding(
                method=binding.method,
                params_type=binding.params_type,
                handler=self._routed_guard(binding.method, routes[binding.method](binding.handler)),
            )
            for binding in super().methods()
        ]

    def _list(self, inner: ExtensionRequestHandler) -> ExtensionRequestHandler:
        async def skills_list(
            ctx: ServerRequestContext[Any, Any], params: SkillsListParams
        ) -> dict[str, Any]:
            listed = await inner(ctx, params)
            if not isinstance(listed, dict):
                raise TypeError(f"{SKILLS_LIST_METHOD} answered {type(listed).__name__}")
            entry = skill_entry(await self._skill.skill())
            others = _without_source_dfo(listed["skills"], uri_of=lambda other: other["uri"])
            return {**listed, "skills": [entry, *others]}

        return skills_list

    def _get(self, inner: ExtensionRequestHandler) -> ExtensionRequestHandler:
        async def skills_get(
            ctx: ServerRequestContext[Any, Any], params: SkillsGetParams
        ) -> BaseModel | dict[str, Any] | None:
            if parse_skill_uri(params.uri) != (SKILL_ID, SKILL_MAIN_FILE):
                return await inner(ctx, params)
            log_skill_read(
                via="extension", kind="load", outcome="ok", skill_id=SKILL_ID, path=SKILL_MAIN_FILE
            )
            return {
                "resultType": "complete",
                "skill": skill_entry(await self._skill.skill()),
                "ttlMs": MAX_AGE_S * 1000,
                "cacheScope": "public",
            }

        return skills_get
