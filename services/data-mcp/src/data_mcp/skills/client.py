"""Shared skills models, bundled guides, and paging for the tool and resource surfaces."""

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

from fastmcp import Skill as AuthoredSkill
from fastmcp.skills.models import MCPSkill
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from data_mcp.refusals.refusal import ToolRefusal

logger = logging.getLogger(__name__)

# The Agent Skills name rule.
SKILL_ID_MAX_CHARS = 64
_SKILL_ID_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

# The Skills API has a route of its own at this segment.
_RESERVED_SKILL_IDS = frozenset({"healthz"})

# `SKILL.md`, or kebab-case segments whose last ends in one extension. A path with `..`, a leading
# slash or a backslash does not match.
SKILL_MAIN_FILE = "SKILL.md"
PATH_MAX_CHARS = 512
_SEGMENT = r"[a-z0-9]+(?:-[a-z0-9]+)*"
_PATH_PATTERN = re.compile(rf"{_SEGMENT}(?:/{_SEGMENT})*\.[a-z0-9]+")

_DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")

# Marks a skill for every conversation. The Skills API serves each front matter scalar as a string,
# so `dfo-advertised: true` arrives as `"true"`.
ADVERTISED_METADATA_KEY = "dfo-advertised"

# A page ends at the last line break in its second half, or at this count when there is none.
PAGE_CHARS = 32_000
_SKILL_TOOL = "get_skill"


class SkillReadRefused(Exception):  # noqa: N818 -- carries a refusal, not a fault
    """A Skills API read that ended in a refusal a caller can act on.

    `upstream_code` is `None` for a read refused before it was sent or whose answer was unusable.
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
        return self.resources[0]

    @property
    def other_files(self) -> list[SkillFile]:
        return self.resources[1:]

    @property
    def advertised(self) -> bool:
        """Every skill, advertised or not, reads by id."""
        return self.advertised_value == "true"

    @property
    def advertised_value(self) -> object:
        metadata = self.frontmatter.get("metadata")
        return metadata.get(ADVERTISED_METADATA_KEY) if isinstance(metadata, dict) else None

    @property
    def description(self) -> str | None:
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
    """`max_age_s` is 0 when the answer had no `max-age`."""

    value: T
    max_age_s: int


_warned_advertised_marks: set[tuple[str, str]] = set()


def advertised_skills(catalogue: SkillList) -> list[SkillSummary]:
    """A skill whose `dfo-advertised` is any value other than `"true"`, such as `"True"` or `"yes"`,
    is left out with a warning, once for each (skill id, value) pair in the process.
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
    """The advertised skills that `skills/list` and `resources/list` both name, each with its
    SEP-2640 entry.

    A skill whose entry FastMCP's `MCPSkill` refuses is left out with a warning, since
    `Client.list_skills` refuses the whole list over one such entry.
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
    return f"skill://{skill_id}/{path}"


class UnreadableSkillEntryError(ValueError):
    """`category` is the text of `str(exc)` before the first colon, a bounded key for warning once."""

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.category = detail.partition(":")[0][:_CATEGORY_MAX_CHARS]


_CATEGORY_MAX_CHARS = 80


def skill_entry(skill: Skill) -> dict[str, Any]:
    """`skill` as a SEP-2640 skill entry.

    Raises:
        UnreadableSkillEntryError: FastMCP's `MCPSkill` refuses the entry, so
            `Client.get_skill` would too.
    """
    block = frontmatter_block(skill.content_text)
    if block is None:
        raise UnreadableSkillEntryError("no front matter block: SKILL.md opens with none")
    return _validated_entry(skill, block)


def entry_refusal(skill_id: str, unreadable: UnreadableSkillEntryError) -> SkillReadRefused:
    return SkillReadRefused(
        ToolRefusal.upstream_response_unusable(
            detail=(
                f"the entry of {skill_uri(skill_id)} is not one a client can read: {unreadable}"
            )
        )
    )


def _validated_entry(skill: SkillSummary, block: str) -> dict[str, Any]:
    """`MCPSkill` is the model FastMCP's client validates each entry with."""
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
    """Each message is followed by `at` and its field path, so the text before the first colon names
    the failure without the path.
    """
    return "; ".join(
        error["msg"].removeprefix("Value error, ")
        + (f": at {'.'.join(map(str, error['loc']))}" if error["loc"] else "")
        for error in exc.errors(include_url=False)
    )


_warned_unreadable_entries: set[tuple[str, str, str]] = set()


def warn_entry_unreadable(
    surface: str, skill_id: str, unreadable: UnreadableSkillEntryError, *, outcome: str
) -> None:
    """Once per (`surface`, `skill_id`, category) in the process. The category is bounded, so the
    set stays small.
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
    """Must make the cut the Skills API makes for a list entry's `frontmatter_text`. Either
    delimiter line may end in spaces or tabs. A leading byte order mark is left out of the block,
    as FastMCP decodes a `SKILL.md` as `utf-8-sig`.
    """
    match = _FRONTMATTER_BLOCK.match(text.removeprefix("\ufeff"))
    return match.group(0) if match else None


@lru_cache(maxsize=256)
def _parse_skill_md(block: str) -> tuple[dict[str, Any] | None, str]:
    """The front matter, or `None` and the error's message. Cached by block, since FastMCP logs one
    INFO line per parse when `metadata` has a non-string value or `allowed-tools` is a list.
    """
    try:
        return AuthoredSkill.from_files({SKILL_MAIN_FILE: block}).frontmatter.root, ""
    except ValidationError as exc:
        return None, _validation_detail(exc)
    except ValueError as exc:
        return None, str(exc)


def listed_skill_entry(skill: SkillSummary) -> dict[str, Any]:
    """The entry for `skills/list`, from the list entry's `frontmatter_text`.

    Raises:
        UnreadableSkillEntryError: The Skills API serves no `frontmatter_text`, or
            FastMCP's `MCPSkill` refuses the entry.
    """
    if skill.frontmatter_text is None:
        raise UnreadableSkillEntryError("no front matter text: the Skills API serves none for it")
    return _validated_entry(skill, skill.frontmatter_text.removeprefix("\ufeff"))


def check_skill_id(skill_id: str) -> ToolRefusal | None:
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
    """Raises `SkillReadRefused` when the Skills API refuses, or when a manifest in its answer does
    not open with `SKILL.md`.
    """
    return Cacheable(
        value=SkillList(skills=[guide.entry for guide in _guide_bundle().values()]),
        max_age_s=_BUNDLE_MAX_AGE_S,
    )


async def fetch_skill(skill_id: str) -> Cacheable[Skill]:
    """Raises `SkillReadRefused` when the id is malformed, the Skills API refuses, or the manifest
    does not open with `SKILL.md`.
    """
    _raise_if_refused(check_skill_id(skill_id))
    return Cacheable(value=_guide(skill_id).entry, max_age_s=_BUNDLE_MAX_AGE_S)


async def fetch_skill_file(skill_id: str, path: str) -> SkillFileContent:
    """Raises `SkillReadRefused` when the id or path is malformed, the Skills API refuses, or its
    answer is not a skill file.
    """
    _raise_if_refused(check_skill_id(skill_id) or check_path(path))
    if (file := _guide(skill_id).files.get(path)) is None:
        raise SkillReadRefused(
            ToolRefusal.skill_resource_not_found(skill_id=skill_id, path=path),
            upstream_code="skill_resource_not_found",
        )
    return file


def page_of(text: str, offset: int) -> Page:
    """The caller checks that `offset` lies inside `text`. `next_offset` is `None` on the last page."""
    end = offset + PAGE_CHARS
    if end >= len(text):
        return Page(text=text[offset:], offset=offset, next_offset=None)
    line_break = text.rfind("\n", offset + PAGE_CHARS // 2, end)
    cut = line_break + 1 if line_break != -1 else end
    return Page(text=text[offset:cut], offset=offset, next_offset=cut)


def offset_refusal(offset: int, *, path: str, length: int) -> ToolRefusal | None:
    """Offset 0 is always valid, so an empty file still reads as one empty page."""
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
    return (
        f"This page ends at character {page.next_offset:,} of {length:,}. Read the rest with "
        f'get_skill(skill_id="{skill_id}", path="{path}", offset={page.next_offset}, '
        f'digest="{digest}").'
    )


_FILE_CALL_LINE = re.compile(r"\bget_skill_file(?=\(skill_id=)")


def name_get_skill_in_call_lines(text: str) -> str:
    """Stored pages and recordings of data-mcp's two-tool shape print `get_skill_file`, which
    neither agent has. Prose that mentions it stays as written. Delete this once no stored turn
    predates the single tool.
    """
    return _FILE_CALL_LINE.sub("get_skill", text)


def with_closing_line(page_text: str, line: str) -> str:
    separator = "\n" if page_text.endswith("\n") else "\n\n"
    return f"{page_text}{separator}{line}" if page_text else line


def _raise_if_refused(refusal: ToolRefusal | None) -> None:
    if refusal is not None:
        raise SkillReadRefused(refusal)
