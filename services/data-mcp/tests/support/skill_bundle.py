"""One skill's files, and a fixture that serves chosen skills as data-mcp's packaged guides."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any

import pytest
from data_mcp.server import mcp
from data_mcp.skills import client as skills_client
from fastmcp import Client
from fastmcp.client.client import CallToolResult

SKILL_ID = "oda-concepts"
SKILL_MD = (
    "---\nname: oda-concepts\ndescription: >-\n  Core ODA concepts: grant equivalents.\n"
    "version: 1.10\n---\n\n# ODA concepts\n\nRead references/core-oda.md first.\n"
)
REFERENCES = {
    "references/core-oda.md": "# Core ODA\n\n" + "Grant equivalents count loans.\n" * 180,
    "references/donor-groupings.md": "# Donor groupings\n\nDAC members.\n",
}

type SkillFiles = Mapping[str, str]
type ServeSkills = Callable[..., None]


def digest_of(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def skill_files(
    *, content_text: str = SKILL_MD, references: Mapping[str, str] = REFERENCES
) -> SkillFiles:
    """A skill's files by path: `content_text` as its `SKILL.md`, and `references`."""
    return {"SKILL.md": content_text, **references}


def skill_md(skill_id: str, *, metadata: str | None = None) -> str:
    """A `SKILL.md` for `skill_id`, with `metadata` as the YAML value of that front matter key."""
    mark = "" if metadata is None else f"metadata: {metadata}\n"
    return f"---\nname: {skill_id}\ndescription: About {skill_id}.\n{mark}---\n\n# {skill_id}\n"


ADVERTISED = '{dfo-advertised: "true"}'


@pytest.fixture
def serve_skills(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[ServeSkills]:
    """A function that makes `skills`, each skill's files by its id, the packaged guides.

    The files go through the service's own loader. The loader refuses a guide FastMCP
    cannot read, so `altered` gives the fields to change on a skill's loaded entry, by
    its id. With no arguments the one skill is `SKILL_ID`.
    """
    load_bundle = skills_client._guide_bundle

    def serve(
        skills: Mapping[str, SkillFiles] | None = None,
        *,
        altered: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        package = tmp_path_factory.mktemp("package")
        for skill_id, files in (skills or {SKILL_ID: skill_files()}).items():
            for path, text in files.items():
                file = package / "guides" / skill_id / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(text.encode())
        monkeypatch.setattr(skills_client, "files", lambda _package: package)
        load_bundle.cache_clear()
        guides = dict(load_bundle())
        for skill_id, fields in (altered or {}).items():
            guide = guides[skill_id]
            guides[skill_id] = replace(guide, entry=guide.entry.model_copy(update=dict(fields)))
        monkeypatch.setattr(skills_client, "_guide_bundle", lambda: guides)

    yield serve
    load_bundle.cache_clear()


async def get_skill(**arguments: Any) -> CallToolResult:
    async with Client(mcp) as client:
        return await client.call_tool(
            "get_skill", {"skill_id": SKILL_ID, **arguments}, raise_on_error=False
        )


def refusal_of(result: CallToolResult) -> dict[str, Any]:
    assert result.is_error is True
    assert result.structured_content is not None
    return result.structured_content
