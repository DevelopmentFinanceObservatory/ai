"""The `get_skill` tool: one skill's `SKILL.md` and its file list, or one of its files.

`search` names the skills that apply to its results, by id and description.
`get_skill` loads one through `data_mcp.skills.client`: the first page of
`SKILL.md` verbatim from the end of its front matter, which `search` already
gave as the skill's description, then the skill's other files with their sizes
and the call that reads one. Structured content is the skill's SEP-2640 entry:
`uri`, `frontmatter`, and `resources` as the full manifest of `uri`, `digest` and
`size`; a skill whose entry FastMCP refuses (`skill_entry` raises
`UnreadableSkillEntryError`) returns the same text with no structured content.

With a `path` it reads one file through `read_skill_file`, by the bundle-relative
path `SKILL.md` links it under, `SKILL.md` itself included, whose first page leaves
its front matter out as the load does. Offsets count from the file's start, front
matter included, so a page's closing line names the same call either way. A file past 32,000
characters comes in pages: each page stops short of the end with a closing line
naming the exact next call, carrying the file's digest, because the combined
server strips structured content and the text is the whole surface there. A
continuation whose digest is not the file's current one refuses
`upstream_version_changed` and names the call that restarts at offset 0. A
continuation without a digest refuses `request_invalid` before any read, since
nothing would tie its page to the revision the earlier pages came from.

Each logical read writes one `skill.read` log line (`data_mcp.skills.read_log`):
a paged read logs once, at offset 0.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Annotated

from fastmcp.tools import ToolResult
from mcp.types import TextContent
from pydantic import Field

from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.refusals.refusal import ToolRefusal, to_tool_result
from data_mcp.skills.client import (
    PATH_MAX_CHARS,
    SKILL_ID_MAX_CHARS,
    SKILL_MAIN_FILE,
    Skill,
    SkillReadRefused,
    UnreadableSkillEntryError,
    check_digest,
    continuation_line,
    fetch_skill,
    fetch_skill_file,
    frontmatter_block,
    offset_refusal,
    page_of,
    skill_entry,
    skill_uri,
    warn_entry_unreadable,
    with_closing_line,
)
from data_mcp.skills.read_log import SkillReadKind, log_skill_read, refused_skill_id


def _file_size(size: int) -> str:
    """A byte count as a reader scans it: `812 B`, `5.5 KB`."""
    return f"{size} B" if size < 1024 else f"{size / 1024:.1f} KB"


def _files_block(skill: Skill) -> str:
    return "\n".join(
        [
            f'Files in this skill; read one with get_skill(skill_id="{skill.id}", path=…):',
            *(f"- {file.path} ({_file_size(file.size)})" for file in skill.other_files),
        ]
    )


def _from_body(text: str, page_text: str, *, offset: int) -> str:
    """`page_text`, the page of `text` at `offset`, less the front matter of `text`
    when the page starts the file."""
    block = frontmatter_block(text) if offset == 0 else None
    if block is None:
        return page_text
    return page_text[len(block) + text.startswith("\ufeff") :].lstrip("\n")


def _render(skill: Skill) -> str:
    """The first page of `SKILL.md` past its front matter, its closing line when it goes
    on, then the file list."""
    page = page_of(skill.content_text, 0)
    rendered = _from_body(skill.content_text, page.text, offset=0)
    if page.next_offset is not None:
        rendered = with_closing_line(
            rendered,
            continuation_line(
                skill_id=skill.id,
                path=SKILL_MAIN_FILE,
                page=page,
                length=len(skill.content_text),
                digest=skill.main_file.digest,
            ),
        )
    if skill.other_files:
        rendered = with_closing_line(rendered, _files_block(skill))
    return rendered


def read_bundled_dfo_faq() -> str:
    """The body of the FAQ bundled for Studio's `explain_dfo`."""
    faq = files("data_mcp.skills").joinpath("guides", "_internal", "dfo-faq", SKILL_MAIN_FILE)
    text = faq.read_text(encoding="utf-8-sig")
    return _from_body(text, text, offset=0)


async def get_skill(
    skill_id: Annotated[
        str,
        Field(
            min_length=1,
            max_length=SKILL_ID_MAX_CHARS,
            description="A guide id: `dfo`, or a methodology guide a search result names.",
        ),
    ],
    path: Annotated[
        str | None,
        Field(
            min_length=1,
            max_length=PATH_MAX_CHARS,
            description=(
                "A file's path exactly as listed, such as references/core-oda.md. Left out, "
                "the tool loads the skill: SKILL.md and its file list. A file refused as "
                "not found is not retried under a guessed path."
            ),
        ),
    ] = None,
    offset: Annotated[
        int,
        Field(
            ge=0,
            description="Where a page starts, in characters: 0, or the offset a closing line names.",
        ),
    ] = 0,
    digest: Annotated[
        str | None,
        Field(
            description="The digest a page's closing line names; required when offset is past 0."
        ),
    ] = None,
) -> ToolResult:
    """Returns a DFO guide by id: its SKILL.md verbatim and the list of its other files,
    or one of those files verbatim when `path` is given. Text past 32,000 characters comes in
    pages; a page that stops short closes with the call that reads on, carrying its
    `offset` and `digest`.
    """
    if path is not None:
        return await read_skill_file(skill_id=skill_id, path=path, offset=offset, digest=digest)
    if offset > 0 or digest is not None:
        if offset == 0:
            log_skill_read(
                via="tool",
                kind="load",
                outcome=ToolErrorCode.REQUEST_INVALID,
                skill_id=None,
                path=None,
            )
        return to_tool_result(
            ToolRefusal.request_invalid(
                tool="get_skill",
                pointer="/path",
                detail=(
                    "offset and digest page a file; pass the path the closing line names, "
                    f'such as path="{SKILL_MAIN_FILE}"'
                ),
            )
        )
    try:
        skill = (await fetch_skill(skill_id)).value
    except SkillReadRefused as refused:
        log_skill_read(
            via="tool",
            kind="load",
            outcome=refused.refusal.code,
            skill_id=None,
            path=None,
        )
        return to_tool_result(refused.refusal)
    try:
        entry = skill_entry(skill)
    except UnreadableSkillEntryError as unreadable:
        # The text is the whole surface a model reads; an entry FastMCP refuses
        # leaves out the structured entry and nothing else.
        warn_entry_unreadable(
            "get_skill", skill.id, unreadable, outcome="it serves its text without an entry"
        )
        entry = None
    log_skill_read(via="tool", kind="load", outcome="ok", skill_id=skill.id, path=SKILL_MAIN_FILE)
    return ToolResult(
        content=[TextContent(type="text", text=_render(skill))],
        structured_content=entry,
        is_error=False,
    )


def _digest_required(*, skill_id: str, path: str) -> ToolRefusal:
    restart = f'get_skill(skill_id="{skill_id}", path="{path}", offset=0)'
    return ToolRefusal.request_invalid(
        tool="get_skill",
        pointer="/digest",
        detail=(
            "a page past offset 0 needs the digest the previous page's closing line names; "
            "make that line's call as written, or read from the start with "
            f"{restart}"
        ),
    )


async def read_skill_file(
    *, skill_id: str, path: str, offset: int, digest: str | None
) -> ToolResult:
    """One page of a skill file, or the refusal for it.

    The read is logged once, from the offset-0 call; later pages of a paged
    read are not.
    """
    kind: SkillReadKind = "load" if path == SKILL_MAIN_FILE else "file"

    def log(outcome: str, *, logged_id: str | None, logged_path: str | None) -> None:
        if offset == 0:
            log_skill_read(
                via="tool", kind=kind, outcome=outcome, skill_id=logged_id, path=logged_path
            )

    if offset > 0 and digest is None:
        return to_tool_result(_digest_required(skill_id=skill_id, path=path))
    if digest is not None and (malformed := check_digest(digest)) is not None:
        log(malformed.code, logged_id=None, logged_path=None)
        return to_tool_result(malformed)
    try:
        file = await fetch_skill_file(skill_id, path)
    except SkillReadRefused as refused:
        log(
            refused.refusal.code,
            logged_id=refused_skill_id(refused.refusal.code, skill_id),
            logged_path=None,
        )
        return to_tool_result(refused.refusal)
    if digest is not None and digest != file.digest:
        refusal = ToolRefusal.skill_file_changed(
            skill_id=skill_id,
            path=path,
            digest=digest,
            current_digest=file.digest,
        )
        log(refusal.code, logged_id=file.skill_id, logged_path=None)
        return to_tool_result(refusal)
    text = file.content_text
    refusal = offset_refusal(offset, path=path, length=len(text))
    if refusal is not None:
        return to_tool_result(refusal)
    log("ok", logged_id=file.skill_id, logged_path=file.path)
    page = page_of(text, offset)
    rendered = _from_body(text, page.text, offset=offset) if path == SKILL_MAIN_FILE else page.text
    if page.next_offset is not None:
        rendered = with_closing_line(
            rendered,
            continuation_line(
                skill_id=skill_id,
                path=path,
                page=page,
                length=len(text),
                digest=file.digest,
            ),
        )
    return ToolResult(
        content=rendered,
        structured_content={
            "uri": skill_uri(skill_id, path),
            "path": path,
            "size": file.size,
            "digest": file.digest,
            "offset": page.offset,
            "next_offset": page.next_offset,
        },
        is_error=False,
    )
