"""Tests for the Skills over MCP extension: `skills/list` and `skills/get`."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from data_mcp.refusals.codes import ToolErrorCode
from data_mcp.skills import client as skills_client
from data_mcp.skills.extension import (
    SKILLS_EXTENSION_ID,
    SkillsExtension,
    SkillsGetParams,
    SkillsListParams,
)
from data_mcp.upstream import holder as client_holder
from fastmcp import Client, FastMCP
from fastmcp.server.extensions import ExtensionRequestHandler
from fastmcp.skills import SkillsClientExtension
from mcp import MCPError
from mcp import types as mt
from mcp_types import INTERNAL_ERROR, INVALID_PARAMS
from pydantic import BaseModel, ConfigDict
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture

from ..support.skills_fixtures import (
    MAX_AGE_S,
    REFERENCES,
    SKILL_ID,
    SKILL_MD,
    _skill_md_of,
    call_tool,
    digest_of,
    list_entry,
    refusal,
    refusing,
    serving_skill,
    skill_body,
)
from ..support.upstream_client import SyncHandler, _client


class _AnyResult(BaseModel):
    """Any result, every field kept as sent."""

    model_config = ConfigDict(extra="allow")


async def _request(
    handler: SyncHandler,
    method: str,
    params: dict[str, Any],
    *,
    extension: SkillsExtension | None = None,
) -> dict[str, Any]:
    server = FastMCP(name="skills")
    server.add_extension(extension or SkillsExtension())
    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        async with Client(server, mode="2026-07-28") as client:
            # A bare `mt.Request` validates `params` as `RequestParams` and drops
            # every field but `_meta`, so they are sent as the extension's own model.
            params_type = SkillsGetParams if method == "skills/get" else SkillsListParams
            result = await client.session.send_request(
                mt.Request(method=method, params=params_type.model_validate(params)), _AnyResult
            )
    return {key: value for key, value in (result.model_extra or {}).items() if key != "_meta"}


async def _refused(handler: SyncHandler, method: str, params: dict[str, Any]) -> MCPError:
    with pytest.raises(MCPError) as raised:
        await _request(handler, method, params)
    return raised.value


def _entry(skill_id: str = SKILL_ID) -> dict[str, Any]:
    files = {"SKILL.md": SKILL_MD, **REFERENCES}
    return {
        "uri": f"skill://{skill_id}/SKILL.md",
        "frontmatter": {
            "name": skill_id,
            "description": "Core ODA concepts: grant equivalents.",
            "version": "1.10",
        },
        "resources": [
            {
                "uri": f"skill://{skill_id}/{path}",
                "digest": digest_of(text),
                "size": len(text.encode()),
            }
            for path, text in files.items()
        ],
    }


async def test_skills_list_names_only_the_advertised_skills() -> None:
    catalogue = [
        list_entry(skill_id="dfo", attached=False, advertised=True),
        list_entry(skill_id="dfo-faq", attached=False),
        list_entry(skill_id="oda-channels", excluded=True),
        list_entry(skill_id="oda-concepts"),
    ]
    requests: list[httpx2.Request] = []
    served_md = _skill_md_of(catalogue[0])

    result = await _request(
        serving_skill(catalogue=catalogue, requests=requests), "skills/list", {}
    )

    # The list door carries each skill's front matter text, so no skill door is read.
    assert [request.url.path for request in requests] == ["/api/skills"]
    assert result == {
        "resultType": "complete",
        "skills": [
            {
                **_entry("dfo"),
                "frontmatter": {
                    **_entry("dfo")["frontmatter"],
                    "metadata": {"dfo-advertised": "true"},
                },
                # The door serves a SKILL.md stating the entry's front matter, and the
                # list door's manifest record describes that file.
                "resources": [
                    {
                        "uri": "skill://dfo/SKILL.md",
                        "digest": digest_of(served_md),
                        "size": len(served_md),
                    },
                    *_entry("dfo")["resources"][1:],
                ],
            }
        ],
        "ttlMs": MAX_AGE_S * 1000,
        "cacheScope": "public",
    }


async def test_skills_get_returns_one_skills_entry_by_its_skill_md_uri() -> None:
    # The list door names no advertised skill, and skills/get still serves this one.
    catalogue = [list_entry()]

    result = await _request(
        serving_skill(catalogue=catalogue), "skills/get", {"uri": f"skill://{SKILL_ID}/SKILL.md"}
    )

    # The entry's front matter is SKILL.md's own, parsed as YAML, so the Skills API's
    # `"1.10"` becomes the number `1.1`.
    assert result == {
        "resultType": "complete",
        "skill": {**_entry(), "frontmatter": {**_entry()["frontmatter"], "version": 1.1}},
        "ttlMs": MAX_AGE_S * 1000,
        "cacheScope": "public",
    }


# A SKILL.md whose front matter holds a number and a boolean, which the Skills API
# serves as the strings they were written as.
_TYPED_SKILL_MD = (
    "---\nname: oda-concepts\ndescription: >-\n  Core ODA concepts: grant equivalents.\n"
    "version: 1.10\nmetadata:\n  dfo-advertised: true\n---\n\n# ODA concepts\n"
)


async def test_every_surface_states_the_parsed_skill_md_front_matter() -> None:
    handler = serving_skill(content_text=_TYPED_SKILL_MD, catalogue=[list_entry(advertised=True)])

    listed = await _request(handler, "skills/list", {})
    got = await _request(handler, "skills/get", {"uri": f"skill://{SKILL_ID}/SKILL.md"})
    tool = await call_tool(handler, "get_skill", {"skill_id": SKILL_ID})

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
            "metadata": {"dfo-advertised": True},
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
    content_text: str,
) -> None:
    server = FastMCP(name="skills")
    server.add_extension(SkillsExtension())
    async with _client(serving_skill(content_text=content_text)) as upstream:
        client_holder.set_client(upstream)
        async with Client(server, mode="auto", extensions=[SkillsClientExtension()]) as client:
            with pytest.raises(MCPError) as raised:
                await client.get_skill(f"skill://{SKILL_ID}/SKILL.md")

    assert raised.value.code == INTERNAL_ERROR
    assert raised.value.message.startswith(f"{ToolErrorCode.UPSTREAM_ERROR}: ")


@pytest.mark.usefixtures("_forget_unparsable_skills")
async def test_skills_get_warns_once_per_skill_and_reason_with_the_detail(
    caplog: pytest.LogCaptureFixture,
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
            await _refused(
                serving_skill(content_text=text),
                "skills/get",
                {"uri": f"skill://{SKILL_ID}/SKILL.md"},
            )

    records = [r for r in caplog.records if r.name == "data_mcp.skills.client"]
    # The two front-matter-less texts share one reason; the name mismatch and each
    # schema failure add one.
    assert len(records) == 4
    assert {r.args[:2] for r in records if isinstance(r.args, tuple)} == {(SKILL_ID, "skills/get")}


def _with_frontmatter(entry: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {**entry, "frontmatter": {**entry["frontmatter"], **fields}}


def _with_digest(entry: dict[str, Any], digest: str) -> dict[str, Any]:
    first, *others = entry["resources"][1:]
    return {**entry, "resources": [entry["resources"][0], {**first, "digest": digest}, *others]}


async def test_skills_list_leaves_out_an_advertised_skill_whose_front_matter_fastmcp_refuses(
    caplog: pytest.LogCaptureFixture,
) -> None:
    catalogue = [
        list_entry(skill_id="dfo", advertised=True),
        # FastMCP's client refuses an entry whose name differs from its URI's id.
        _with_frontmatter(list_entry(skill_id="renamed", advertised=True), name="other"),
        # And one whose description is over SkillFrontmatter's 1024 characters.
        _with_frontmatter(list_entry(skill_id="wordy", advertised=True), description="x" * 1025),
        {**list_entry(skill_id="bare", advertised=True), "frontmatter_text": None},
        {
            **list_entry(skill_id="broken", advertised=True),
            "frontmatter_text": "---\nname: [\n---\n",
        },
        _with_digest(list_entry(skill_id="shouty", advertised=True), "sha256:" + "A" * 64),
        list_entry(skill_id="oda-concepts", advertised=True),
    ]
    requests: list[httpx2.Request] = []
    handler = serving_skill(catalogue=catalogue, requests=requests)

    skills_client._warned_unreadable_entries.clear()
    with caplog.at_level(logging.WARNING, logger="data_mcp.skills.client"):
        first = await _request(handler, "skills/list", {})
        second = await _request(handler, "skills/list", {})

    assert [request.url.path for request in requests] == ["/api/skills"] * 2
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


async def test_a_skill_md_led_by_a_byte_order_mark_is_read_on_both_methods() -> None:
    handler = serving_skill(
        content_text="\ufeff" + SKILL_MD, catalogue=[list_entry(advertised=True)]
    )

    listed = await _request(handler, "skills/list", {})
    got = await _request(handler, "skills/get", {"uri": f"skill://{SKILL_ID}/SKILL.md"})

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
def test_the_front_matter_cut_is_the_apis_cut(text: str, block: str | None) -> None:
    assert skills_client.frontmatter_block(text) == block


async def test_skills_get_logs_the_requested_skill_id_when_its_entry_cannot_be_built(
    read_lines: Callable[[], list[dict[str, Any]]],
) -> None:
    handler = serving_skill(content_text="# ODA concepts\n\nNo front matter.\n")

    await _refused(handler, "skills/get", {"uri": f"skill://{SKILL_ID}/SKILL.md"})

    [line] = read_lines()
    assert (line["outcome"], line["skill_id"]) == (ToolErrorCode.UPSTREAM_ERROR, SKILL_ID)


async def test_skills_list_refuses_as_an_internal_error_when_the_list_door_refuses() -> None:
    error = await _refused(refusing(400, "request_invalid"), "skills/list", {})

    assert error.code == INTERNAL_ERROR


async def test_skills_list_parses_each_skill_md_once_per_version(
    caplog: pytest.LogCaptureFixture,
) -> None:
    boolean_mark = "---\nname: dfo\ndescription: x\nmetadata:\n  dfo-advertised: true\n---\n"
    catalogue = [{**list_entry(skill_id="dfo", advertised=True), "frontmatter_text": boolean_mark}]
    handler = serving_skill(catalogue=catalogue)

    skills_client._parse_skill_md.cache_clear()
    with caplog.at_level(logging.INFO, logger="fastmcp.skills._snapshot"):
        await _request(handler, "skills/list", {})
        await _request(handler, "skills/list", {})

    assert len([r for r in caplog.records if r.name == "fastmcp.skills._snapshot"]) == 1


async def test_an_answer_without_a_max_age_gives_a_ttl_of_zero() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        del request
        return httpx2.Response(200, json=skill_body())

    result = await _request(handler, "skills/get", {"uri": f"skill://{SKILL_ID}/SKILL.md"})

    assert result["ttlMs"] == 0


@pytest.mark.parametrize(
    "uri",
    [
        "dfo://artifact/x",
        f"skill://{SKILL_ID}",
        f"skill://{SKILL_ID}/references/core-oda.md",
        f"skill://{SKILL_ID}/_manifest",
    ],
)
async def test_skills_get_refuses_a_uri_that_is_not_a_skill_md_uri(uri: str) -> None:
    requests: list[httpx2.Request] = []

    error = await _refused(serving_skill(requests=requests), "skills/get", {"uri": uri})

    assert requests == []
    assert error.code == INVALID_PARAMS
    assert error.message.startswith(f"request_invalid: {uri!r} ")


async def test_skills_get_refuses_a_malformed_id_as_invalid_params() -> None:
    error = await _refused(serving_skill(), "skills/get", {"uri": "skill://Not_An_Id/SKILL.md"})

    assert error.code == INVALID_PARAMS
    assert error.message.startswith("request_invalid: ")
    assert "'Not_An_Id' is not a skill id" in error.message


async def test_skills_get_refuses_an_unknown_skill_as_invalid_params() -> None:
    error = await _refused(serving_skill(), "skills/get", {"uri": "skill://no-such-skill/SKILL.md"})

    assert (error.code, error.message) == (
        INVALID_PARAMS,
        "skill_not_found: No skill has the id 'no-such-skill'.",
    )


def _unmounted(request: httpx2.Request) -> httpx2.Response:
    del request
    return refusal(404, "not_found")


@pytest.mark.parametrize("method", ["skills/list", "skills/get"])
@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (_unmounted, "capability_unavailable: This deployment serves no skills."),
        (
            refusing(503, "service_unavailable"),
            "service_unavailable: The skill catalogue is still loading; retry shortly.",
        ),
    ],
    ids=["unmounted", "building"],
)
async def test_an_unmounted_or_building_skills_api_is_an_internal_error(
    method: str, handler: SyncHandler, message: str
) -> None:
    error = await _refused(handler, method, {"uri": f"skill://{SKILL_ID}/SKILL.md"})

    assert (error.code, error.message) == (INTERNAL_ERROR, message)


async def test_the_guard_wraps_each_method_the_extension_binds() -> None:
    guarded: list[str] = []

    def guard(method: str, handler: ExtensionRequestHandler) -> ExtensionRequestHandler:
        async def wrapped(ctx: Any, params: Any) -> Any:
            guarded.append(method)
            return await handler(ctx, params)

        return wrapped

    extension = SkillsExtension(guard=guard)
    await _request(serving_skill(), "skills/list", {}, extension=extension)

    assert [binding.method for binding in extension.methods()] == ["skills/list", "skills/get"]
    assert guarded == ["skills/list"]


def test_the_extension_declares_the_skills_identifier_with_no_settings() -> None:
    extension = SkillsExtension()

    assert (extension.identifier, extension.settings()) == (SKILLS_EXTENSION_ID, {})
    assert SKILLS_EXTENSION_ID == "io.modelcontextprotocol/skills"


@pytest.mark.parametrize(
    ("uri", "outcome", "skill_id"),
    [
        (f"skill://{SKILL_ID}/SKILL.md", "ok", SKILL_ID),
        ("skill://no-such-skill/SKILL.md", "skill_not_found", None),
        ("https://example.org/x", "request_invalid", None),
    ],
    ids=["served", "unknown_skill", "not_a_skill_uri"],
)
async def test_skills_get_logs_one_skill_read_line(
    read_lines: Callable[[], list[dict[str, Any]]], uri: str, outcome: str, skill_id: str | None
) -> None:
    with contextlib.suppress(MCPError):
        await _request(serving_skill(), "skills/get", {"uri": uri})

    [line] = read_lines()
    assert (line["via"], line["kind"], line["outcome"], line["skill_id"]) == (
        "extension",
        "load",
        outcome,
        skill_id,
    )
    assert line["path"] == ("SKILL.md" if outcome == "ok" else None)
