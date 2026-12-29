"""Tests for the Skills over MCP extension: `skills/list` and `skills/get`."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from typing import Any

import pytest
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.skills import client as skills_client
from data_mcp.skills.extension import (
    SKILLS_EXTENSION_ID,
    SkillsExtension,
    SkillsGetParams,
    SkillsListParams,
)
from fastmcp import Client, FastMCP
from fastmcp.server.extensions import ExtensionRequestHandler
from fastmcp.skills import SkillsClientExtension
from mcp import MCPError
from mcp import types as mt
from mcp_types import INTERNAL_ERROR, INVALID_PARAMS
from pydantic import BaseModel, ConfigDict
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.skill_bundle import (
    ADVERTISED,
    SKILL_ID,
    ServeSkills,
    digest_of,
    get_skill,
    skill_files,
    skill_md,
)

pytestmark = pytest.mark.usefixtures("native_readers")

_SKILL_URI = f"skill://{SKILL_ID}/SKILL.md"
# The packaged guides change only with a release, so a client may hold them for a day.
_TTL_MS = 86_400_000


class _AnyResult(BaseModel):
    """Any result, every field kept as sent."""

    model_config = ConfigDict(extra="allow")


async def _request(
    method: str, params: dict[str, Any], *, extension: SkillsExtension | None = None
) -> dict[str, Any]:
    server = FastMCP(name="skills")
    server.add_extension(extension or SkillsExtension())
    async with Client(server, mode="2026-07-28") as client:
        # A bare `mt.Request` validates `params` as `RequestParams` and drops
        # every field but `_meta`, so they are sent as the extension's own model.
        params_type = SkillsGetParams if method == "skills/get" else SkillsListParams
        result = await client.session.send_request(
            mt.Request(method=method, params=params_type.model_validate(params)), _AnyResult
        )
    return {key: value for key, value in (result.model_extra or {}).items() if key != "_meta"}


async def _refused(method: str, params: dict[str, Any]) -> MCPError:
    with pytest.raises(MCPError) as raised:
        await _request(method, params)
    return raised.value


def _resources(skill_id: str, files: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {"uri": f"skill://{skill_id}/{path}", "digest": digest_of(text), "size": len(text.encode())}
        for path, text in files.items()
    ]


async def test_skills_list_names_only_the_advertised_skills(serve_skills: ServeSkills) -> None:
    advertised = {"SKILL.md": skill_md("dfo", metadata=ADVERTISED), "references/a.md": "# A\n"}
    serve_skills({"dfo": advertised, "oda-channels": {"SKILL.md": skill_md("oda-channels")}})

    result = await _request("skills/list", {})

    assert result == {
        "resultType": "complete",
        "skills": [
            {
                "uri": "skill://dfo/SKILL.md",
                "frontmatter": {
                    "name": "dfo",
                    "description": "About dfo.",
                    "metadata": {"dfo-advertised": "true"},
                },
                "resources": _resources("dfo", advertised),
            }
        ],
        "ttlMs": _TTL_MS,
        "cacheScope": "public",
    }


async def test_skills_get_returns_one_skills_entry_by_its_skill_md_uri(
    serve_skills: ServeSkills,
) -> None:
    # The skill is not advertised, and skills/get still serves it.
    serve_skills()

    result = await _request("skills/get", {"uri": _SKILL_URI})

    # The front matter is parsed as YAML, so `version: 1.10` reads as the number `1.1`.
    assert result == {
        "resultType": "complete",
        "skill": {
            "uri": _SKILL_URI,
            "frontmatter": {
                "name": SKILL_ID,
                "description": "Core ODA concepts: grant equivalents.",
                "version": 1.1,
            },
            "resources": _resources(SKILL_ID, dict(skill_files())),
        },
        "ttlMs": _TTL_MS,
        "cacheScope": "public",
    }


async def test_every_surface_states_the_parsed_skill_md_front_matter(
    serve_skills: ServeSkills,
) -> None:
    text = (
        "---\nname: oda-concepts\ndescription: >-\n  Core ODA concepts: grant equivalents.\n"
        'version: 1.10\nmetadata:\n  dfo-advertised: "true"\n  reviewed: true\n---\n\n# ODA\n'
    )
    serve_skills({SKILL_ID: skill_files(content_text=text)})

    listed = await _request("skills/list", {})
    got = await _request("skills/get", {"uri": _SKILL_URI})
    tool = await get_skill()

    [listed_entry] = listed["skills"]
    assert tool.structured_content is not None
    assert (
        listed_entry["frontmatter"]
        == got["skill"]["frontmatter"]
        == tool.structured_content["frontmatter"]
        == {
            "name": SKILL_ID,
            "description": "Core ODA concepts: grant equivalents.",
            "version": 1.1,
            "metadata": {"dfo-advertised": "true", "reviewed": True},
        }
    )


@pytest.fixture
def _forget_unparsable_skills() -> None:
    skills_client._warned_unreadable_entries.clear()


_UNREADABLE_SKILL_MDS = {
    "no-front-matter": "# ODA concepts\n\nNo front matter.\n",
    "no-description": "---\nname: oda-concepts\n---\n",
    "other-name": "---\nname: other\ndescription: x\n---\n",
}


@pytest.mark.parametrize(
    "content_text", list(_UNREADABLE_SKILL_MDS.values()), ids=list(_UNREADABLE_SKILL_MDS)
)
async def test_skills_get_refuses_a_skill_md_fastmcp_cannot_read_as_an_internal_error(
    serve_skills: ServeSkills, content_text: str
) -> None:
    serve_skills(altered={SKILL_ID: {"content_text": content_text}})
    server = FastMCP(name="skills")
    server.add_extension(SkillsExtension())
    async with Client(server, mode="auto", extensions=[SkillsClientExtension()]) as client:
        with pytest.raises(MCPError) as raised:
            await client.get_skill(_SKILL_URI)

    assert raised.value.code == INTERNAL_ERROR
    assert raised.value.message.startswith(f"{ToolErrorCode.UPSTREAM_ERROR}: ")


@pytest.mark.usefixtures("_forget_unparsable_skills")
async def test_skills_get_warns_once_per_skill_and_reason_with_the_detail(
    serve_skills: ServeSkills, caplog: pytest.LogCaptureFixture
) -> None:
    unparsable = [
        "# No front matter\n",
        "# No front matter, other prose\n",
        *_UNREADABLE_SKILL_MDS.values(),
        # Two schema failures for one skill differ in their message.
        "---\nname: oda-concepts\ndescription: x\nlicense: 3\n---\n",
    ]

    with caplog.at_level(logging.WARNING, logger="data_mcp.skills.client"):
        for text in unparsable:
            serve_skills(altered={SKILL_ID: {"content_text": text}})
            await _refused("skills/get", {"uri": _SKILL_URI})

    records = [r for r in caplog.records if r.name == "data_mcp.skills.client"]
    # The two front-matter-less texts share one reason; the name mismatch and each
    # schema failure add one.
    assert len(records) == 4
    assert {r.args[:2] for r in records if isinstance(r.args, tuple)} == {(SKILL_ID, "skills/get")}


@pytest.mark.usefixtures("_forget_unparsable_skills")
async def test_skills_list_leaves_out_an_advertised_skill_whose_front_matter_fastmcp_refuses(
    serve_skills: ServeSkills, caplog: pytest.LogCaptureFixture
) -> None:
    def frontmatter(name: str, description: str = "x") -> dict[str, str]:
        return {"frontmatter_text": f"---\nname: {name}\ndescription: {description}\n---\n"}

    skill_ids = ["bare", "broken", "dfo", "oda-concepts", "renamed", "shouty", "wordy"]
    digest = {"path": "SKILL.md", "size": 1, "digest": "sha256:" + "A" * 64, "media_type": "x"}
    serve_skills(
        {skill_id: {"SKILL.md": skill_md(skill_id, metadata=ADVERTISED)} for skill_id in skill_ids},
        altered={
            "bare": {"frontmatter_text": None},
            "broken": {"frontmatter_text": "---\nname: [\n---\n"},
            # FastMCP's client refuses an entry whose name differs from its URI's id.
            "renamed": frontmatter("other"),
            "shouty": {"resources": [skills_client.SkillFile.model_validate(digest)]},
            # And one whose description is over SkillFrontmatter's 1024 characters.
            "wordy": frontmatter("wordy", "x" * 1025),
        },
    )

    with caplog.at_level(logging.WARNING, logger="data_mcp.skills.client"):
        first = await _request("skills/list", {})
        second = await _request("skills/list", {})

    assert [entry["uri"] for entry in first["skills"]] == [
        "skill://dfo/SKILL.md",
        "skill://oda-concepts/SKILL.md",
    ]
    assert second == first
    # One warning per skill and reason in the process, its first argument the skill id.
    records = [r for r in caplog.records if r.name == "data_mcp.skills.client"]
    warned = [r.args[0] for r in records if isinstance(r.args, tuple) and r.args]
    assert sorted(warned) == ["bare", "broken", "renamed", "shouty", "wordy"]
    assert len(records) == 5


async def test_a_skill_md_led_by_a_byte_order_mark_is_read_on_both_methods(
    serve_skills: ServeSkills,
) -> None:
    text = "\ufeff" + skill_md(SKILL_ID, metadata=ADVERTISED)
    serve_skills({SKILL_ID: skill_files(content_text=text)})

    listed = await _request("skills/list", {})
    got = await _request("skills/get", {"uri": _SKILL_URI})

    [listed_entry] = listed["skills"]
    assert listed_entry["frontmatter"] == got["skill"]["frontmatter"]
    assert listed_entry["frontmatter"]["name"] == SKILL_ID


@pytest.mark.parametrize(
    ("text", "block"),
    [
        ("---\nname: x\n---\nbody\n", "---\nname: x\n---\n"),
        ("---\r\nname: x\r\n---\r\nbody", "---\r\nname: x\r\n---\r\n"),
        ("---\nname: x\n--- \nbody\n", "---\nname: x\n--- \n"),
        ("--- \nname: x\n---\t\nbody\n", "--- \nname: x\n---\t\n"),
        ("\ufeff---\nname: x\n---", "---\nname: x\n---"),
        ("---\n---\nbody", "---\n---\n"),
        ("---\nname: x\n---not a closing line\n", None),
        ("body\n---\nname: x\n---\n", None),
    ],
    ids=[
        "lf",
        "crlf",
        "closing-trailing-space",
        "both-trailing",
        "bom",
        "empty",
        "no-close",
        "late",
    ],
)
def test_the_front_matter_is_cut_at_its_own_closing_line(text: str, block: str | None) -> None:
    assert skills_client.frontmatter_block(text) == block


async def test_skills_get_logs_the_requested_skill_id_when_its_entry_cannot_be_built(
    serve_skills: ServeSkills, read_lines: Callable[[], list[dict[str, Any]]]
) -> None:
    serve_skills(altered={SKILL_ID: {"content_text": "# ODA concepts\n\nNo front matter.\n"}})

    await _refused("skills/get", {"uri": _SKILL_URI})

    [line] = read_lines()
    assert (line["outcome"], line["skill_id"]) == (ToolErrorCode.UPSTREAM_ERROR, SKILL_ID)


async def test_skills_list_parses_each_skill_md_once_per_version(
    serve_skills: ServeSkills, caplog: pytest.LogCaptureFixture
) -> None:
    # FastMCP logs one INFO line per parse of a `metadata` that holds a non-string value.
    text = skill_md("dfo", metadata='{dfo-advertised: "true", level: 3}')
    serve_skills({"dfo": {"SKILL.md": text}})

    caplog.clear()
    skills_client._parse_skill_md.cache_clear()
    with caplog.at_level(logging.INFO, logger="fastmcp.skills._snapshot"):
        await _request("skills/list", {})
        await _request("skills/list", {})

    assert len([r for r in caplog.records if r.name == "fastmcp.skills._snapshot"]) == 1


@pytest.mark.parametrize(
    "uri",
    [
        "dfo://artifact/x",
        f"skill://{SKILL_ID}",
        f"skill://{SKILL_ID}/references/core-oda.md",
        f"skill://{SKILL_ID}/_manifest",
    ],
)
async def test_skills_get_refuses_a_uri_that_is_not_a_skill_md_uri(
    serve_skills: ServeSkills, uri: str
) -> None:
    serve_skills()

    error = await _refused("skills/get", {"uri": uri})

    assert error.code == INVALID_PARAMS
    assert error.message.startswith(f"request_invalid: {uri!r} ")


async def test_skills_get_refuses_a_malformed_id_as_invalid_params(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    error = await _refused("skills/get", {"uri": "skill://Not_An_Id/SKILL.md"})

    assert error.code == INVALID_PARAMS
    assert error.message.startswith("request_invalid: ")
    assert "'Not_An_Id' is not a skill id" in error.message


async def test_skills_get_refuses_an_unknown_skill_as_invalid_params(
    serve_skills: ServeSkills,
) -> None:
    serve_skills()

    error = await _refused("skills/get", {"uri": "skill://no-such-skill/SKILL.md"})

    assert (error.code, error.message) == (
        INVALID_PARAMS,
        "skill_not_found: No skill has the id 'no-such-skill'.",
    )


async def test_the_guard_wraps_each_method_the_extension_binds(serve_skills: ServeSkills) -> None:
    serve_skills()
    guarded: list[str] = []

    def guard(method: str, handler: ExtensionRequestHandler) -> ExtensionRequestHandler:
        async def wrapped(ctx: Any, params: Any) -> Any:
            guarded.append(method)
            return await handler(ctx, params)

        return wrapped

    extension = SkillsExtension(guard=guard)
    await _request("skills/list", {}, extension=extension)

    assert [binding.method for binding in extension.methods()] == ["skills/list", "skills/get"]
    assert guarded == ["skills/list"]


def test_the_extension_declares_the_skills_identifier_with_no_settings() -> None:
    extension = SkillsExtension()

    assert (extension.identifier, extension.settings()) == (SKILLS_EXTENSION_ID, {})
    assert SKILLS_EXTENSION_ID == "io.modelcontextprotocol/skills"


@pytest.mark.parametrize(
    ("uri", "outcome", "skill_id"),
    [
        (_SKILL_URI, "ok", SKILL_ID),
        ("skill://no-such-skill/SKILL.md", "skill_not_found", None),
        ("https://example.org/x", "request_invalid", None),
    ],
    ids=["served", "unknown_skill", "not_a_skill_uri"],
)
async def test_skills_get_logs_one_skill_read_line(
    serve_skills: ServeSkills,
    read_lines: Callable[[], list[dict[str, Any]]],
    uri: str,
    outcome: str,
    skill_id: str | None,
) -> None:
    serve_skills()

    with contextlib.suppress(MCPError):
        await _request("skills/get", {"uri": uri})

    [line] = read_lines()
    assert (line["via"], line["kind"], line["outcome"], line["skill_id"]) == (
        "extension",
        "load",
        outcome,
        skill_id,
    )
    assert line["path"] == ("SKILL.md" if outcome == "ok" else None)
