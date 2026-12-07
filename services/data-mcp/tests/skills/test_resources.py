"""Tests for the `skill://` resources data-mcp serves over the Skills API."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
import pytest
from data_mcp.server import mcp
from data_mcp.skills import client as skills_client
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.exceptions import FastMCPDeprecationWarning
from fastmcp.utilities.skills import download_skill, list_skills
from mcp import MCPError
from mcp.types import TextResourceContents
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.skills_fixtures import (
    REFERENCES,
    SKILL_ID,
    SKILL_MD,
    digest_of,
    file_body,
    list_entry,
    refusal,
    refusing,
    serving_skill,
)
from ..support.upstream_client import SyncHandler, _client


@asynccontextmanager
async def _connected(handler: SyncHandler) -> AsyncIterator[Client]:
    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            yield client


async def _read(handler: SyncHandler, uri: str) -> TextResourceContents:
    async with _connected(handler) as client:
        [content] = await client.read_resource(uri)
    assert isinstance(content, TextResourceContents)
    return content


async def _refused(handler: SyncHandler, uri: str) -> str:
    async with _connected(handler) as client:
        with pytest.raises(MCPError) as raised:
            await client.read_resource(uri)
    return str(raised.value)


# Listing


async def test_each_advertised_skill_lists_its_skill_md_and_manifest() -> None:
    # Attachment governs what search names and the advertised mark governs the
    # listings, so an unattached skill can be listed and an attached one left out.
    catalogue = [
        list_entry(skill_id="dfo", attached=False, advertised=True),
        list_entry(skill_id="oda-concepts"),
        list_entry(skill_id="dfo-faq", attached=False),
        list_entry(skill_id="oda-channels", excluded=True),
        list_entry(skill_id="oda-measures", advertised=True),
    ]

    async with _connected(serving_skill(catalogue=catalogue)) as client:
        listed = await client.list_resources()

    assert [(str(r.uri), r.mime_type, r.description) for r in listed] == [
        ("skill://dfo/SKILL.md", "text/markdown", "Core ODA concepts: grant equivalents."),
        ("skill://dfo/_manifest", "application/json", "File listing for dfo"),
        (
            "skill://oda-measures/SKILL.md",
            "text/markdown",
            "Core ODA concepts: grant equivalents.",
        ),
        ("skill://oda-measures/_manifest", "application/json", "File listing for oda-measures"),
    ]


@pytest.mark.parametrize(
    "unlistable",
    [{"description": "x" * 1025}, {"name": "other"}],
    ids=["long-description", "other-name"],
)
async def test_an_advertised_skill_that_skills_list_leaves_out_is_not_listed(
    unlistable: dict[str, Any],
) -> None:
    entry = list_entry(skill_id="dfo", advertised=True)
    catalogue = [
        {**entry, "frontmatter": {**entry["frontmatter"], **unlistable}},
        list_entry(skill_id="oda-measures", advertised=True),
    ]

    async with _connected(serving_skill(catalogue=catalogue)) as client:
        listed = await client.list_resources()

    assert [str(r.uri) for r in listed] == [
        "skill://oda-measures/SKILL.md",
        "skill://oda-measures/_manifest",
    ]


@pytest.mark.parametrize(
    "metadata",
    [{"dfo-advertised": "false"}, {"dfo-advertised": "True"}, {"other": "true"}, "true"],
    ids=["false", "capitalised", "other-key", "not-a-map"],
)
async def test_a_skill_not_marked_exactly_true_is_not_listed(metadata: object) -> None:
    catalogue = [list_entry(skill_id="dfo", attached=False, metadata=metadata)]

    async with _connected(serving_skill(catalogue=catalogue)) as client:
        listed = await client.list_resources()

    assert listed == []


@pytest.fixture(autouse=True)
def _forget_warned_marks() -> None:
    skills_client._warned_advertised_marks.clear()


@pytest.mark.parametrize(
    ("metadata", "warned"),
    [
        ({"dfo-advertised": "yes"}, [("dfo", "yes")]),
        ({"dfo-advertised": "True"}, [("dfo", "True")]),
        ({"other": "true"}, []),
        ("true", []),
    ],
    ids=["yes", "capitalised", "other-key", "not-a-map"],
)
async def test_a_near_miss_on_the_advertised_mark_warns_once_per_process(
    metadata: object, warned: list[tuple[str, str]], caplog: pytest.LogCaptureFixture
) -> None:
    catalogue = [
        list_entry(skill_id="dfo", attached=False, metadata=metadata),
        list_entry(skill_id="oda-concepts"),
        list_entry(skill_id="oda-measures", advertised=True),
    ]

    with caplog.at_level(logging.WARNING, logger="data_mcp.skills.client"):
        async with _connected(serving_skill(catalogue=catalogue)) as client:
            await client.list_resources()
            await client.list_resources()

    # Each warning's arguments are the skill id, the key, the value and "true".
    records = [r for r in caplog.records if r.name == "data_mcp.skills.client"]
    assert all(r.levelno == logging.WARNING for r in records)
    assert [(r.args[0], r.args[2]) for r in records if isinstance(r.args, tuple)] == warned
    assert len(records) == len(warned)


async def test_fastmcps_resource_listing_finds_the_listed_skills() -> None:
    async with _connected(serving_skill(catalogue=[list_entry(advertised=True)])) as client:
        skills = await client.list_skill_resources()

    assert [(str(skill.uri), skill.description) for skill in skills] == [
        (f"skill://{SKILL_ID}/SKILL.md", "Core ODA concepts: grant equivalents.")
    ]


async def test_a_list_read_that_fails_lists_no_skills() -> None:
    async with _connected(refusing(503, "service_unavailable")) as client:
        listed = await client.list_resources()

    assert listed == []


async def test_the_file_template_is_listed_beside_the_artifact_template() -> None:
    async with _connected(serving_skill()) as client:
        templates = await client.list_resource_templates()

    assert "skill://{skill_id}/{path*}" in [template.uri_template for template in templates]


# Reading


async def test_skill_md_reads_verbatim_from_the_resources_door() -> None:
    requests: list[httpx2.Request] = []

    content = await _read(serving_skill(requests=requests), f"skill://{SKILL_ID}/SKILL.md")

    assert [request.url.path for request in requests] == [
        f"/api/skills/{SKILL_ID}/resources/SKILL.md"
    ]
    assert (content.text, content.mime_type) == (SKILL_MD, "text/markdown")


async def test_the_manifest_lists_every_file_with_its_size_and_digest() -> None:
    content = await _read(serving_skill(), f"skill://{SKILL_ID}/_manifest")

    files = {"SKILL.md": SKILL_MD, **REFERENCES}
    assert content.mime_type == "application/json"
    assert json.loads(content.text) == {
        "skill": SKILL_ID,
        "files": [
            {"path": path, "size": len(text.encode()), "hash": digest_of(text)}
            for path, text in files.items()
        ],
    }


async def test_a_template_read_carries_the_media_type_the_skills_api_reports() -> None:
    path = "references/core-oda.md"
    served = serving_skill()

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith(f"/resources/{path}"):
            return httpx2.Response(
                200, json={**file_body(path, REFERENCES[path]), "media_type": "text/x-reference"}
            )
        return served(request)

    content = await _read(handler, f"skill://{SKILL_ID}/{path}")

    assert (content.text, content.mime_type) == (REFERENCES[path], "text/x-reference")


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("SKILL.md", SKILL_MD),
        ("references/donor-groupings.md", REFERENCES["references/donor-groupings.md"]),
    ],
    ids=["skill-md", "template"],
)
async def test_a_read_serves_a_skill_the_list_leaves_out(path: str, text: str) -> None:
    async with _connected(serving_skill(catalogue=[list_entry()])) as client:
        listed = await client.list_resources()
        [content] = await client.read_resource(f"skill://{SKILL_ID}/{path}")

    assert listed == []
    assert isinstance(content, TextResourceContents)
    assert content.text == text


async def test_fastmcps_read_skill_fetches_every_file_against_the_manifest(
    tmp_path: Path,
) -> None:
    skill_dir = tmp_path / SKILL_ID
    async with _connected(serving_skill()) as client:
        skill = await client.read_skill(f"skill://{SKILL_ID}/SKILL.md")
    skill.to_directory(skill_dir)

    written = {
        str(path.relative_to(skill_dir)): path.read_text()
        for path in skill_dir.rglob("*")
        if path.is_file()
    }
    assert written == {"SKILL.md": SKILL_MD, **REFERENCES}


async def test_fastmcp_4_1s_skill_helpers_list_and_download_through_the_manifest(
    tmp_path: Path,
) -> None:
    # FastMCP 4.1 clients have only these helpers, which find skills through
    # `resources/list` and fetch files against the `_manifest` resource.
    async with _connected(serving_skill(catalogue=[list_entry(advertised=True)])) as client:
        with pytest.warns(FastMCPDeprecationWarning):
            listed = await list_skills(client)
        with pytest.warns(FastMCPDeprecationWarning):
            skill_dir = await download_skill(client, SKILL_ID, tmp_path)

    assert [(skill.name, skill.description) for skill in listed] == [
        (SKILL_ID, "Core ODA concepts: grant equivalents.")
    ]
    written = {
        str(path.relative_to(skill_dir)): path.read_text()
        for path in skill_dir.rglob("*")
        if path.is_file()
    }
    assert written == {"SKILL.md": SKILL_MD, **REFERENCES}


# Refusals, each written for the caller


def _unmounted(request: httpx2.Request) -> httpx2.Response:
    del request
    return refusal(404, "not_found")


@pytest.mark.parametrize(
    ("handler", "uri", "message"),
    [
        (
            serving_skill(),
            "skill://no-such-skill/SKILL.md",
            "skill_not_found: No skill has the id 'no-such-skill'.",
        ),
        (
            serving_skill(),
            "skill://no-such-skill/_manifest",
            "skill_not_found: No skill has the id 'no-such-skill'.",
        ),
        (
            serving_skill(),
            f"skill://{SKILL_ID}/references/missing.md",
            f"skill_resource_not_found: Skill '{SKILL_ID}' has no file "
            "'references/missing.md'; get_skill lists its files.",
        ),
        (
            _unmounted,
            f"skill://{SKILL_ID}/SKILL.md",
            "capability_unavailable: This deployment serves no skills.",
        ),
        (
            refusing(503, "service_unavailable"),
            f"skill://{SKILL_ID}/references/core-oda.md",
            "service_unavailable: The skill catalogue is still loading; retry shortly.",
        ),
    ],
    ids=["unknown-skill", "unknown-skill-manifest", "unknown-file", "unmounted", "building"],
)
async def test_each_skills_api_refusal_fails_the_read_as_written(
    handler: SyncHandler, uri: str, message: str
) -> None:
    assert await _refused(handler, uri) == message


async def test_a_malformed_skill_id_fails_before_any_request() -> None:
    requests: list[httpx2.Request] = []

    message = await _refused(serving_skill(requests=requests), "skill://Not_An_Id/SKILL.md")

    assert requests == []
    assert message.startswith("request_invalid: ")
    assert "'Not_An_Id' is not a skill id" in message


async def test_an_unmounted_skills_api_is_confirmed_by_its_healthz_probe() -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return refusal(404, "not_found")

    await _refused(handler, f"skill://{SKILL_ID}/SKILL.md")

    assert [request.url.path for request in requests][-1] == "/api/skills/healthz"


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
    read_lines: Callable[[], list[dict[str, Any]]], uri: str, kind: str, path: str
) -> None:
    await _read(serving_skill(), uri)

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
async def test_a_refused_resource_read_logs_only_the_ids_the_api_confirmed(
    read_lines: Callable[[], list[dict[str, Any]]], uri: str, outcome: str, skill_id: str | None
) -> None:
    await _refused(serving_skill(), uri)

    [line] = read_lines()
    assert (line["outcome"], line["skill_id"], line["path"]) == (outcome, skill_id, None)
