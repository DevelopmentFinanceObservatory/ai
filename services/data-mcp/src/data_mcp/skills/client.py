"""Reads apis' Skills API for every data-mcp layer that serves skills.

The module holds the skill id and bundle-relative path grammar, the models of
the three doors data-mcp reads (`GET /api/skills`, `GET /api/skills/{skill_id}`
and `GET /api/skills/{skill_id}/resources/{path}`), the SEP-2640 skill entry
built from a skill door answer or a list door entry, the mapping of the Skills API's
refusals onto the tool refusal grammar, and the paging both skill tools
share. Requests go through `get_client()`, whose probe of
`/api/skills/healthz` tells an unmounted Skills API from an unknown id.

A read that fails raises `SkillReadRefused` carrying the mapped
`ToolRefusal` and the Skills API's own code, so a tool returns the refusal and
the resource layer and the Skills over MCP extension word it for their own
callers.
"""

from __future__ import annotations

import hashlib
import logging
import re
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import Any, Self

import httpx2
from common.mcp.refusal import shape_mismatch_detail, unparsed_detail
from fastmcp import Skill as AuthoredSkill
from fastmcp.skills.models import MCPSkill
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from data_mcp.refusals.refusal import ToolRefusal, from_upstream_error
from data_mcp.settings import settings
from data_mcp.upstream.errors import UpstreamError, UpstreamSurfaceUnavailable
from data_mcp.upstream.holder import get_client

logger = logging.getLogger(__name__)

# The Agent Skills name rule the Skills API reads ids by: kebab-case segments
# of lower-case letters and digits, at most 64 characters.
SKILL_ID_MAX_CHARS = 64
_SKILL_ID_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# The Skills API routes this segment to a door of its own, so no skill
# carries it as an id.
_RESERVED_SKILL_IDS = frozenset({"healthz"})

# A bundle-relative path: `SKILL.md`, or kebab-case segments whose last ends
# in one extension, as a folder followed by a file name does. A path with `..`, a
# leading slash or a backslash falls outside it.
SKILL_MAIN_FILE = "SKILL.md"
PATH_MAX_CHARS = 512
_SEGMENT = r"[a-z0-9]+(?:-[a-z0-9]+)*"
_PATH_PATTERN = re.compile(rf"{_SEGMENT}(?:/{_SEGMENT})*\.[a-z0-9]+")

_DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")

# The front matter `metadata` key that marks a skill for every conversation. The
# Agent Skills specification leaves `metadata` to each publisher as a map of
# strings, and the Skills API serves the front matter whole, every scalar a
# string, so `dfo-advertised: true` arrives as `"true"`. A model learns of any
# other skill when a `search` result names it.
ADVERTISED_METADATA_KEY = "dfo-advertised"

_LIST_ROUTE = "/api/skills"
_SKILL_ROUTE = "/api/skills/{skill_id}"
_FILE_ROUTE = "/api/skills/{skill_id}/resources/{path}"

# The most characters one page of a skill file carries. A page ends at the
# last line break in its second half, or at this count when there is none.
PAGE_CHARS = 32_000

_UNMOUNTED_DETAIL = "this deployment does not serve the Skills API"

# The tool a skill read's `request_invalid` names.
_SKILL_TOOL = "get_skill"

_MAX_AGE = re.compile(r"(?:^|,)\s*max-age\s*=\s*(\d+)\s*(?:,|$)", re.IGNORECASE)


class SkillReadRefused(Exception):  # noqa: N818 -- carries a refusal, not a fault
    """A Skills API read that ended in a refusal a caller can act on.

    `upstream_code` is the `code` of the `UpstreamError` the read failed with,
    and `None` for a read refused before it was sent or whose answer was
    unusable.
    """

    def __init__(self, refusal: ToolRefusal, *, upstream_code: str | None = None) -> None:
        super().__init__(refusal.message)
        self.refusal = refusal
        self.upstream_code = upstream_code


class SkillFile(BaseModel):
    """One manifest entry: a file of the skill with its size and digest."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    path: str
    size: int
    digest: str
    media_type: str


class SkillSummary(BaseModel):
    """The fields of one Skills API list entry that data-mcp reads.

    `frontmatter_text` is `SKILL.md`'s front matter block verbatim, from the
    opening `---` line through the closing `---` line with its newline, and `None`
    when the file has none or the block is over the Skills API's 64 KiB bound.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str
    frontmatter: dict[str, Any]
    frontmatter_text: str | None = None
    attached: bool
    excluded: bool
    resources: list[SkillFile]

    @model_validator(mode="after")
    def _manifest_opens_with_skill_md(self) -> Self:
        if not self.resources or self.resources[0].path != SKILL_MAIN_FILE:
            raise ValueError(f"the manifest does not open with {SKILL_MAIN_FILE}")
        return self

    @property
    def main_file(self) -> SkillFile:
        """The manifest entry for `SKILL.md`, which the manifest lists first."""
        return self.resources[0]

    @property
    def other_files(self) -> list[SkillFile]:
        """Every manifest entry after `SKILL.md`, in path order."""
        return self.resources[1:]

    @property
    def advertised(self) -> bool:
        """Whether the skill is marked for every conversation, so the skill listings
        (`resources/list`, `skills/list`) name it: its front matter's `metadata`
        maps `dfo-advertised` to `"true"`. Every skill, advertised or not, reads by id.
        """
        return self.advertised_value == "true"

    @property
    def advertised_value(self) -> object:
        """The front matter's `metadata.dfo-advertised` as written, or `None` without one."""
        metadata = self.frontmatter.get("metadata")
        return metadata.get(ADVERTISED_METADATA_KEY) if isinstance(metadata, dict) else None

    @property
    def description(self) -> str | None:
        """The front matter's `description`, when it is a string."""
        description = self.frontmatter.get("description")
        return description if isinstance(description, str) else None


class Skill(SkillSummary):
    """The fields of the Skills API's skill door that data-mcp reads."""

    content_text: str


class SkillList(BaseModel):
    """The fields of the Skills API's list door that data-mcp reads."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    skills: list[SkillSummary]


class SkillFileContent(BaseModel):
    """The Skills API's resources door: one file and its manifest facts."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    skill_id: str
    path: str
    size: int
    digest: str
    media_type: str
    content_text: str


@dataclass(frozen=True, kw_only=True)
class Page:
    """One page of a text: its characters and where the next page starts."""

    text: str
    offset: int
    next_offset: int | None


@dataclass(frozen=True, kw_only=True)
class Cacheable[T]:
    """A Skills API answer and the seconds its `Cache-Control: max-age` lets it be held.

    `max_age_s` is 0 when the answer carried no `max-age`.
    """

    value: T
    max_age_s: int


_warned_advertised_marks: set[tuple[str, str]] = set()


def advertised_skills(catalogue: SkillList) -> list[SkillSummary]:
    """The skills of `catalogue` the skill listings name, in catalogue order.

    A skill whose `dfo-advertised` holds any value other than `"true"`, such as
    `"True"` or `"yes"`, is left out. The first listing to meet each (skill id, value)
    pair in the process warns, naming the skill and the value.
    """
    advertised = []
    for skill in catalogue.skills:
        if skill.advertised:
            advertised.append(skill)
        elif (value := skill.advertised_value) is not None:
            if (skill.id, repr(value)) in _warned_advertised_marks:
                continue
            _warned_advertised_marks.add((skill.id, repr(value)))
            logger.warning(
                "skill listing: %s sets metadata.%s to %r, not %r, so it is not listed",
                skill.id,
                ADVERTISED_METADATA_KEY,
                value,
                "true",
            )
    return advertised


def listed_skills(catalogue: SkillList) -> list[tuple[SkillSummary, dict[str, Any]]]:
    """The advertised skills of `catalogue` that a listing can name, each with its
    SEP-2640 entry, in catalogue order: advertised, and with an entry FastMCP's
    `MCPSkill` accepts.

    `skills/list` and the `SKILL.md` and `_manifest` resources of `resources/list`
    take this set, so the listings agree on which skills they name. A skill whose
    entry FastMCP refuses is left out, since `Client.list_skills` refuses the whole
    list over one such entry; the first listing to leave out each (skill id, reason)
    warns.
    """
    listed = []
    for skill in advertised_skills(catalogue):
        try:
            listed.append((skill, listed_skill_entry(skill)))
        except UnreadableSkillEntryError as unreadable:
            warn_entry_unreadable(
                "listing", skill.id, unreadable, outcome="the listing leaves it out"
            )
    return listed


def skill_uri(skill_id: str, path: str = SKILL_MAIN_FILE) -> str:
    """The `skill://` URI of one file of a skill."""
    return f"skill://{skill_id}/{path}"


class UnreadableSkillEntryError(ValueError):
    """A skill whose SEP-2640 entry FastMCP's `MCPSkill` refuses.

    `str(exc)` is the full detail. `category` is its text before the first colon,
    at most `_CATEGORY_MAX_CHARS` characters, a bounded key for warning once.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.category = detail.partition(":")[0][:_CATEGORY_MAX_CHARS]


_CATEGORY_MAX_CHARS = 80


def skill_entry(skill: Skill) -> dict[str, Any]:
    """`skill` as a SEP-2640 skill entry: `uri`, `frontmatter`, and `resources`
    as the full manifest of `uri`, `digest` and `size`.

    `frontmatter` is the parse of `SKILL.md`'s front matter block that
    `listed_skill_entry` makes of the list door's copy, so every surface that
    states a skill's front matter (`skills/list`, `skills/get` and the `get_skill`
    tool's structured result) states the same values.

    Raises:
        UnreadableSkillEntryError: FastMCP's `MCPSkill` refuses the entry, so
            `Client.get_skill` would too. The caller words the consequence.
    """
    block = frontmatter_block(skill.content_text)
    if block is None:
        raise UnreadableSkillEntryError("no front matter block: SKILL.md opens with none")
    return _validated_entry(skill, block)


def entry_refusal(skill_id: str, unreadable: UnreadableSkillEntryError) -> SkillReadRefused:
    """The refusal of a read whose skill entry FastMCP refuses."""
    return SkillReadRefused(
        ToolRefusal.upstream_response_unusable(
            detail=(
                f"the entry of {skill_uri(skill_id)} is not one a client can read: {unreadable}"
            )
        )
    )


def _validated_entry(skill: SkillSummary, block: str) -> dict[str, Any]:
    """The entry for `skill` with the front matter parsed from `block`, once
    `MCPSkill`, the model FastMCP's client validates each entry with, accepts it."""
    frontmatter, error = _parse_skill_md(block)
    if frontmatter is None:
        raise UnreadableSkillEntryError(error)
    entry = {
        "uri": skill_uri(skill.id),
        "frontmatter": deepcopy(frontmatter),
        "resources": [
            {"uri": skill_uri(skill.id, file.path), "digest": file.digest, "size": file.size}
            for file in skill.resources
        ],
    }
    try:
        MCPSkill.model_validate(entry)
    except ValidationError as exc:
        raise UnreadableSkillEntryError(_validation_detail(exc)) from exc
    return entry


def _validation_detail(exc: ValidationError) -> str:
    """The messages of `exc`, each followed by `at` and its field path when it has one,
    so the text before the first colon names the failure without the path."""
    return "; ".join(
        error["msg"].removeprefix("Value error, ")
        + (f": at {'.'.join(map(str, error['loc']))}" if error["loc"] else "")
        for error in exc.errors(include_url=False)
    )


# The (surface, skill id, category) triples an unreadable entry has warned of in this process.
_warned_unreadable_entries: set[tuple[str, str, str]] = set()


def warn_entry_unreadable(
    surface: str, skill_id: str, unreadable: UnreadableSkillEntryError, *, outcome: str
) -> None:
    """Warn that `skill_id`'s entry is unreadable on `surface`, with `outcome` stating
    what the surface does about it, the first time the process meets the (`surface`,
    `skill_id`, category) triple. The category is bounded, so the set stays small
    while the message carries the full detail.
    """
    key = (surface, skill_id, unreadable.category)
    if key in _warned_unreadable_entries:
        return
    _warned_unreadable_entries.add(key)
    logger.warning(
        "skill %s: FastMCP cannot read its entry on %s, so %s: %s",
        skill_id,
        surface,
        outcome,
        unreadable,
    )


_FRONTMATTER_BLOCK = re.compile(
    r"\A---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|\Z)", re.MULTILINE | re.DOTALL
)


def frontmatter_block(text: str) -> str | None:
    """`text`'s front matter block, from the opening `---` line through the closing
    `---` line and its newline, or `None` when `text` has none: the cut the Skills API
    makes for a list entry's `frontmatter_text`. Either delimiter line may carry
    trailing spaces or tabs, and the closing one begins its line. One leading byte
    order mark is not part of the block, as FastMCP decodes a `SKILL.md` as `utf-8-sig`.
    """
    match = _FRONTMATTER_BLOCK.match(text.removeprefix("\ufeff"))
    return match.group(0) if match else None


@lru_cache(maxsize=256)
def _parse_skill_md(block: str) -> tuple[dict[str, Any] | None, str]:
    """FastMCP's parse of one front matter block: the front matter, or `None` and
    the error's message.

    FastMCP logs one INFO line per parse when `metadata` holds a non-string value or
    `allowed-tools` is a list, so the parse is cached by block, which fixes it once
    per skill version.
    """
    try:
        return AuthoredSkill.from_files({SKILL_MAIN_FILE: block}).frontmatter.root, ""
    except ValidationError as exc:
        return None, _validation_detail(exc)
    except ValueError as exc:
        return None, str(exc)


def listed_skill_entry(skill: SkillSummary) -> dict[str, Any]:
    """`skill` as the SEP-2640 entry `skills/list` names, its front matter parsed from
    the list entry's `frontmatter_text` as `skill_entry` parses the whole file's block.

    Raises:
        UnreadableSkillEntryError: the Skills API serves no `frontmatter_text`, or
            FastMCP's `MCPSkill` refuses the entry.
    """
    if skill.frontmatter_text is None:
        raise UnreadableSkillEntryError("no front matter text: the Skills API serves none for it")
    return _validated_entry(skill, skill.frontmatter_text.removeprefix("\ufeff"))


def check_skill_id(skill_id: str) -> ToolRefusal | None:
    """A refusal for an id no skill can carry, or `None` for one that might."""
    if not _SKILL_ID_PATTERN.fullmatch(skill_id) or len(skill_id) > SKILL_ID_MAX_CHARS:
        return ToolRefusal.request_invalid(
            tool=_SKILL_TOOL,
            pointer="/skill_id",
            detail=(
                f"{skill_id!r} is not a skill id; an id is lower-case letters and digits in "
                f"hyphen-separated words, at most {SKILL_ID_MAX_CHARS} characters, as a "
                "search result names it"
            ),
        )
    if skill_id in _RESERVED_SKILL_IDS:
        return ToolRefusal.skill_not_found(skill_id=skill_id)
    return None


def check_path(path: str) -> ToolRefusal | None:
    """A refusal for a path no skill file can carry, or `None` for one that might."""
    if path == SKILL_MAIN_FILE or (len(path) <= PATH_MAX_CHARS and _PATH_PATTERN.fullmatch(path)):
        return None
    return ToolRefusal.request_invalid(
        tool=_SKILL_TOOL,
        pointer="/path",
        detail=(
            f"{path!r} is not a skill file path; a path is {SKILL_MAIN_FILE} or one "
            "get_skill lists, such as references/core-oda.md"
        ),
    )


def check_digest(digest: str) -> ToolRefusal | None:
    """A refusal for a digest that is not `sha256:` and 64 hex digits."""
    if _DIGEST_PATTERN.fullmatch(digest):
        return None
    return ToolRefusal.request_invalid(
        tool=_SKILL_TOOL,
        pointer="/digest",
        detail=(
            f"{digest!r} is not a file digest; pass the digest a page's closing line names, "
            "sha256: followed by 64 hex digits"
        ),
    )


_BUNDLE_MAX_AGE_S = 86_400


def _bundle_texts(directory: Traversable, *, prefix: str = "") -> dict[str, bytes]:
    content = {}
    for entry in directory.iterdir():
        name = f"{prefix}{entry.name}"
        if entry.is_dir():
            content.update(_bundle_texts(entry, prefix=f"{name}/"))
        elif entry.name.endswith(".md") and check_path(name) is None:
            content[name] = entry.read_bytes()
    return content


def _bundle_file(skill_id: str, path: str, blob: bytes) -> SkillFileContent:
    return SkillFileContent(
        skill_id=skill_id,
        path=path,
        size=len(blob),
        digest=f"sha256:{hashlib.sha256(blob).hexdigest()}",
        media_type="text/markdown",
        content_text=blob.decode("utf-8"),
    )


@dataclass(frozen=True)
class _LocalGuide:
    entry: Skill
    files: dict[str, SkillFileContent]


def _bundle_guide(directory: Traversable) -> _LocalGuide:
    skill_id = directory.name
    resources = {
        path: _bundle_file(skill_id, path, body)
        for path, body in sorted(_bundle_texts(directory).items())
    }
    main = resources[SKILL_MAIN_FILE]
    frontmatter_text = frontmatter_block(main.content_text)
    frontmatter, issue = _parse_skill_md(frontmatter_text or "")
    if frontmatter is None or frontmatter.get("name") != skill_id:
        raise ValueError(f"unreadable guide front matter for {skill_id}: {issue}")
    entry = Skill(
        id=skill_id,
        frontmatter=frontmatter,
        frontmatter_text=frontmatter_text,
        attached=False,
        excluded=False,
        content_text=main.content_text,
        resources=[
            SkillFile(
                path=resource.path,
                size=resource.size,
                digest=resource.digest,
                media_type=resource.media_type,
            )
            for resource in resources.values()
        ],
    )
    return _LocalGuide(entry=entry, files=resources)


@lru_cache(maxsize=1)
def _guide_bundle() -> dict[str, _LocalGuide]:
    root = files("data_mcp.skills").joinpath("guides")
    return {
        entry.name: _bundle_guide(entry)
        for entry in sorted(root.iterdir(), key=lambda entry: entry.name)
        if entry.is_dir() and entry.joinpath(SKILL_MAIN_FILE).is_file()
    }


def _guide(skill_id: str) -> _LocalGuide:
    if (guide := _guide_bundle().get(skill_id)) is None:
        raise SkillReadRefused(
            ToolRefusal.skill_not_found(skill_id=skill_id), upstream_code="skill_not_found"
        )
    return guide


async def fetch_skill_list() -> Cacheable[SkillList]:
    """Read the catalogue from `GET /api/skills`, with its `max-age`.

    Raises:
        SkillReadRefused: the Skills API refused, or its answer is not a list
            of skills whose manifests open with `SKILL.md`.
    """
    if settings().local_skills_enabled:
        return Cacheable(
            value=SkillList(skills=[guide.entry for guide in _guide_bundle().values()]),
            max_age_s=_BUNDLE_MAX_AGE_S,
        )
    response = await _get("/api/skills", route=_LIST_ROUTE)
    return Cacheable(
        value=_parse(SkillList, _json(response), what="skill list"),
        max_age_s=_max_age_s(response),
    )


async def fetch_skill(skill_id: str) -> Cacheable[Skill]:
    """Read one skill from `GET /api/skills/{skill_id}`, with its `max-age`.

    Raises:
        SkillReadRefused: the id is malformed, the Skills API refused, or its
            answer is not a skill whose manifest opens with `SKILL.md`.
    """
    _raise_if_refused(check_skill_id(skill_id))
    if settings().local_skills_enabled:
        return Cacheable(value=_guide(skill_id).entry, max_age_s=_BUNDLE_MAX_AGE_S)
    response = await _get(f"/api/skills/{skill_id}", route=_SKILL_ROUTE, skill_id=skill_id)
    return Cacheable(
        value=_parse(Skill, _json(response), what="skill"), max_age_s=_max_age_s(response)
    )


async def fetch_skill_file(skill_id: str, path: str) -> SkillFileContent:
    """Read one file from `GET /api/skills/{skill_id}/resources/{path}`.

    Raises:
        SkillReadRefused: the id or path is malformed, the Skills API refused,
            or its answer is not a skill file.
    """
    _raise_if_refused(check_skill_id(skill_id) or check_path(path))
    if settings().local_skills_enabled:
        if (file := _guide(skill_id).files.get(path)) is None:
            raise SkillReadRefused(
                ToolRefusal.skill_resource_not_found(skill_id=skill_id, path=path),
                upstream_code="skill_resource_not_found",
            )
        return file
    response = await _get(
        f"/api/skills/{skill_id}/resources/{path}", route=_FILE_ROUTE, skill_id=skill_id, path=path
    )
    return _parse(SkillFileContent, _json(response), what="skill file")


def page_of(text: str, offset: int) -> Page:
    """The page of `text` that starts at character `offset`.

    A page holds at most `PAGE_CHARS` characters and, when the text goes on
    past it, ends just after the last line break in its second half, or at
    `PAGE_CHARS` when that half has none. `next_offset` is where the next
    page starts, and `None` on the last page. The caller checks that
    `offset` lies inside `text`.
    """
    end = offset + PAGE_CHARS
    if end >= len(text):
        return Page(text=text[offset:], offset=offset, next_offset=None)
    line_break = text.rfind("\n", offset + PAGE_CHARS // 2, end)
    cut = line_break + 1 if line_break != -1 else end
    return Page(text=text[offset:cut], offset=offset, next_offset=cut)


def offset_refusal(offset: int, *, path: str, length: int) -> ToolRefusal | None:
    """A refusal for an `offset` outside a text of `length` characters.

    Offset 0 is always valid, so an empty file still reads as one empty page.
    """
    if offset == 0 or 0 < offset < length:
        return None
    return ToolRefusal.request_invalid(
        tool=_SKILL_TOOL,
        pointer="/offset",
        detail=(
            f"offset {offset} is outside {path}, which is {length} characters; pass 0 or "
            "the offset a page's closing line names"
        ),
    )


def continuation_line(*, skill_id: str, path: str, page: Page, length: int, digest: str) -> str:
    """The closing line of a page that stops short of the end: the exact call next."""
    return (
        f"This page ends at character {page.next_offset:,} of {length:,}. Read the rest with "
        f'get_skill(skill_id="{skill_id}", path="{path}", offset={page.next_offset}, '
        f'digest="{digest}").'
    )


# The tool name in a call line a page prints, `get_skill_file(skill_id=...`.
_FILE_CALL_LINE = re.compile(r"\bget_skill_file(?=\(skill_id=)")


def name_get_skill_in_call_lines(text: str) -> str:
    """`text` with each printed `get_skill_file(skill_id=...` call line naming `get_skill`.

    Both agents hold one skill tool, `get_skill`, which takes the same arguments. A
    page stored before that, and a recording made from data-mcp's two-tool shape,
    print the other name. Prose that mentions `get_skill_file` stays as written.
    Delete this once no stored turn predates the single tool.
    """
    return _FILE_CALL_LINE.sub("get_skill", text)


def with_closing_line(page_text: str, line: str) -> str:
    """`page_text` followed by `line` after a blank line."""
    separator = "\n" if page_text.endswith("\n") else "\n\n"
    return f"{page_text}{separator}{line}" if page_text else line


def _raise_if_refused(refusal: ToolRefusal | None) -> None:
    if refusal is not None:
        raise SkillReadRefused(refusal)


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
