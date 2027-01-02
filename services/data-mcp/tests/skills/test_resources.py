"""Tests for the `skill://` resources data-mcp serves from its packaged guides."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from data_mcp.server import mcp
from data_mcp.skills import client as skills_client
from data_mcp.skills.client import SkillFileContent
from fastmcp import Client
from fastmcp.exceptions import FastMCPDeprecationWarning
from fastmcp.utilities.skills import download_skill, list_skills
from mcp import MCPError
from mcp.types import TextResourceContents
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.skill_bundle import (
    ADVERTISED,
    REFERENCES,
    SKILL_ID,
    SKILL_MD,
    ServeSkills,
    digest_of,
    skill_files,
    skill_md,
)

pytestmark = pytest.mark.usefixtures("native_readers")


async def _read(uri: str) -> TextResourceContents:
    async with Client(mcp) as client:
        [content] = await client.read_resource(uri)
    assert isinstance(content, TextResourceContents)
    return content


async def _refused(uri: str) -> str:
    async with Client(mcp) as client:
        with pytest.raises(MCPError) as raised:
            await client.read_resource(uri)
    return str(raised.value)


# Listing


def _skill(skill_id: str, *, metadata: str | None = None) -> dict[str, dict[str, str]]:
    return {skill_id: {"SKILL.md": skill_md(skill_id, metadata=metadata)}}


async def test_each_advertised_skill_lists_its_skill_md_and_manifest(
    serve_skills: ServeSkills,
) -> None:
    serve_skills(
        _skill("dfo", metadata=ADVERTISED)
        | _skill("oda-concepts")
        | _skill("oda-measures", metadata=ADVERTISED)
    )

    async with Client(mcp) as client:
        listed = await client.list_resources()

    assert [(str(r.uri), r.mime_type, r.description) for r in listed] == [
        ("skill://dfo/SKILL.md", "text/markdown", "About dfo."),
        ("skill://dfo/_manifest", "application/json", "File listing for dfo"),
        ("skill://oda-measures/SKILL.md", "text/markdown", "About oda-measures."),
        ("skill://oda-measures/_manifest", "application/json", "File listing for oda-measures"),
    ]


@pytest.mark.parametrize(
    "unlistable",
    [
        f"---\nname: dfo\ndescription: {'x' * 1025}\n---\n",
        "---\nname: other\ndescription: x\n---\n",
    ],
    ids=["long-description", "other-name"],
)
async def test_an_advertised_skill_that_skills_list_leaves_out_is_not_listed(
    serve_skills: ServeSkills, unlistable: str
) -> None:
    serve_skills(
        _skill("dfo", metadata=ADVERTISED) | _skill("oda-measures", metadata=ADVERTISED),
        altered={"dfo": {"frontmatter_text": unlistable}},
    )

    async with Client(mcp) as client:
        listed = await client.list_resources()

    assert [str(r.uri) for r in listed] == [
        "skill://oda-measures/SKILL.md",
        "skill://oda-measures/_manifest",
    ]


@pytest.fixture(autouse=True)
def _forget_warned_marks() -> None:
    skills_client._warned_advertised_marks.clear()


@pytest.mark.parametrize(
    ("metadata", "warned"),
    [
        ('{dfo-advertised: "false"}', [("dfo", "false")]),
        ('{dfo-advertised: "yes"}', [("dfo", "yes")]),
        ('{dfo-advertised: "True"}', [("dfo", "True")]),
        ('{other: "true"}', []),
        (None, []),
    ],
    ids=["false", "yes", "capitalised", "other-key", "no-metadata"],
)
async def test_a_skill_not_marked_exactly_true_is_not_listed_and_warns_once_per_process(
    serve_skills: ServeSkills,
    metadata: str | None,
    warned: list[tuple[str, str]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    serve_skills(
        _skill("dfo", metadata=metadata)
        | _skill("oda-concepts")
        | _skill("oda-measures", metadata=ADVERTISED)
    )

    with caplog.at_level(logging.WARNING, logger="data_mcp.skills.client"):
        async with Client(mcp) as client:
            listed = await client.list_resources()
            await client.list_resources()

    assert {str(r.uri).split("/")[2] for r in listed} == {"oda-measures"}
    # Each warning's arguments are the skill id, the key, the value and "true".
    records = [r for r in caplog.records if r.name == "data_mcp.skills.client"]
    assert all(r.levelno == logging.WARNING for r in records)
    assert [(r.args[0], r.args[2]) for r in records if isinstance(r.args, tuple)] == warned
    assert len(records) == len(warned)


async def test_a_skill_whose_metadata_is_not_a_map_is_not_listed(
    serve_skills: ServeSkills,
) -> None:
    serve_skills(_skill("dfo"), altered={"dfo": {"frontmatter": {"metadata": "true"}}})

    async with Client(mcp) as client:
        assert await client.list_resources() == []


async def test_fastmcps_resource_listing_finds_the_listed_skills(
    serve_skills: ServeSkills,
) -> None:
    serve_skills(_skill("dfo", metadata=ADVERTISED))

    async with Client(mcp) as client:
        skills = await client.list_skill_resources()

    assert [(str(skill.uri), skill.description) for skill in skills] == [
        ("skill://dfo/SKILL.md", "About dfo.")
    ]


async def test_the_file_template_is_listed_beside_the_artifact_template(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    async with Client(mcp) as client:
        templates = await client.list_resource_templates()

    assert "skill://{skill_id}/{path*}" in [template.uri_template for template in templates]


# Reading


async def test_the_manifest_lists_every_file_with_its_size_and_digest(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    content = await _read(f"skill://{SKILL_ID}/_manifest")

    assert content.mime_type == "application/json"
    assert json.loads(content.text) == {
        "skill": SKILL_ID,
        "files": [
            {"path": path, "size": len(text.encode()), "hash": digest_of(text)}
            for path, text in skill_files().items()
        ],
    }


async def test_a_template_read_carries_the_media_type_the_file_states(
    serve_skills: ServeSkills, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = "references/core-oda.md"
    bundle_file = skills_client._bundle_file

    def typed(skill_id: str, name: str, blob: bytes) -> SkillFileContent:
        file = bundle_file(skill_id, name, blob)
        return file.model_copy(update={"media_type": "text/x-reference"}) if name == path else file

    monkeypatch.setattr(skills_client, "_bundle_file", typed)
    serve_skills()

    content = await _read(f"skill://{SKILL_ID}/{path}")

    assert (content.text, content.mime_type) == (REFERENCES[path], "text/x-reference")


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("SKILL.md", SKILL_MD),
        ("references/donor-groupings.md", REFERENCES["references/donor-groupings.md"]),
    ],
    ids=["skill-md", "template"],
)
async def test_a_read_serves_verbatim_a_skill_the_list_leaves_out(
    serve_skills: ServeSkills, path: str, text: str
) -> None:
    serve_skills()

    async with Client(mcp) as client:
        listed = await client.list_resources()
    content = await _read(f"skill://{SKILL_ID}/{path}")

    assert listed == []
    assert (content.text, content.mime_type) == (text, "text/markdown")


def _written(folder: Path) -> dict[str, str]:
    return {
        str(path.relative_to(folder)): path.read_text()
        for path in folder.rglob("*")
        if path.is_file()
    }


async def test_fastmcps_read_skill_fetches_every_file_against_the_manifest(
    serve_skills: ServeSkills, tmp_path: Path
) -> None:
    serve_skills()

    async with Client(mcp) as client:
        skill = await client.read_skill(f"skill://{SKILL_ID}/SKILL.md")
    skill.to_directory(tmp_path / SKILL_ID)

    assert _written(tmp_path / SKILL_ID) == skill_files()


async def test_fastmcp_4_1s_skill_helpers_list_and_download_through_the_manifest(
    serve_skills: ServeSkills, tmp_path: Path
) -> None:
    # FastMCP 4.1 clients have only these helpers, which find skills through
    # `resources/list` and fetch files against the `_manifest` resource.
    files = skill_files(content_text=skill_md(SKILL_ID, metadata=ADVERTISED))
    serve_skills({SKILL_ID: files})

    async with Client(mcp) as client:
        with pytest.warns(FastMCPDeprecationWarning):
            listed = await list_skills(client)
        with pytest.warns(FastMCPDeprecationWarning):
            skill_dir = await download_skill(client, SKILL_ID, tmp_path)

    assert [(skill.name, skill.description) for skill in listed] == [
        (SKILL_ID, f"About {SKILL_ID}.")
    ]
    assert _written(skill_dir) == files


# Refusals, each written for the caller


@pytest.mark.parametrize(
    ("uri", "message"),
    [
        (
            "skill://no-such-skill/SKILL.md",
            "skill_not_found: No skill has the id 'no-such-skill'.",
        ),
        (
            "skill://no-such-skill/_manifest",
            "skill_not_found: No skill has the id 'no-such-skill'.",
        ),
        (
            f"skill://{SKILL_ID}/references/missing.md",
            f"skill_resource_not_found: Skill '{SKILL_ID}' has no file "
            "'references/missing.md'; get_skill lists its files.",
        ),
    ],
    ids=["unknown-skill", "unknown-skill-manifest", "unknown-file"],
)
async def test_each_refusal_fails_the_read_as_written(
    serve_skills: ServeSkills, uri: str, message: str
) -> None:
    serve_skills()

    assert await _refused(uri) == message


async def test_a_malformed_skill_id_fails_the_read(serve_skills: ServeSkills) -> None:
    serve_skills()

    message = await _refused("skill://Not_An_Id/SKILL.md")

    assert message.startswith("request_invalid: ")
    assert "'Not_An_Id' is not a skill id" in message


@pytest.mark.parametrize(
    ("uri", "kind", "path"),
    [
        (f"skill://{SKILL_ID}/SKILL.md", "load", "SKILL.md"),
        (f"skill://{SKILL_ID}/_manifest", "manifest", "_manifest"),
        (f"skill://{SKILL_ID}/references/core-oda.md", "file", "references/core-oda.md"),
    ],
    ids=["load", "manifest", "file"],
)
async def test_a_resource_read_logs_one_skill_read_line_by_kind(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
    uri: str,
    kind: str,
    path: str,
) -> None:
    serve_skills()

    await _read(uri)

    [line] = read_lines()
    assert (line["event"], line["via"], line["kind"], line["path"], line["outcome"]) == (
        "skill.read",
        "resource",
        kind,
        path,
        "ok",
    )
    assert line["skill_id"] == SKILL_ID


@pytest.mark.parametrize(
    ("uri", "outcome", "skill_id"),
    [
        ("skill://no-such-skill/SKILL.md", "skill_not_found", None),
        (f"skill://{SKILL_ID}/references/guessed.md", "skill_resource_not_found", SKILL_ID),
    ],
    ids=["unknown_skill", "unknown_file"],
)
async def test_a_refused_resource_read_logs_only_the_ids_the_catalogue_holds(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
    uri: str,
    outcome: str,
    skill_id: str | None,
) -> None:
    serve_skills()

    await _refused(uri)

    [line] = read_lines()
    assert (line["outcome"], line["skill_id"], line["path"]) == (outcome, skill_id, None)
