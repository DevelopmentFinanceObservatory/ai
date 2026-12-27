"""Combined MCP clients use the upstream Skills API when readers roll back."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from data_mcp.skills.client import frontmatter_block
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.skills import SkillsClientExtension
from harness.server import create_app
from harness.settings import Settings
from mcp import MCPError
from mcp import types as mt
from mcp.types import INTERNAL_ERROR, INVALID_PARAMS

from ..support.public_mcp.public_mcp_skills import (
    ADVERTISED,
    SKILL_MAX_AGE_S,
    SKILL_MD,
    SKILL_REFERENCE,
    SKILL_REFERENCE_MD,
    extension_request,
    skills_api,
    skills_building,
    skills_refusal,
    skills_unmounted,
    skills_upstream,
)
from .test_combined import (
    COMBINED,
    REVISIONS,
    TOKEN,
    _stub_platform,  # noqa: F401 -- autouse fixture
)


@pytest.fixture(autouse=True)
def _rollback_skills(monkeypatch: pytest.MonkeyPatch) -> None:
    for switch in (
        "V2_GRAPH_ENABLED",
        "V2_PRESENTATION_ENABLED",
        "V2_COMPONENTS_ENABLED",
        "LOCAL_SKILLS_ENABLED",
    ):
        monkeypatch.setenv(switch, "false")


@REVISIONS
async def test_the_combined_server_lists_only_advertised_skills_and_reads_any(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with skills_upstream(skills_api):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
        ):
            assert client.protocol_version == revision
            listed = [str(r.uri) for r in await client.list_resources()]
            [skill_md] = await client.read_resource("skill://oda-concepts/SKILL.md")
            [reference] = await client.read_resource(f"skill://oda-concepts/{SKILL_REFERENCE}")
            loaded = await client.call_tool("get_methodology", {"skill_id": "oda-concepts"})

    # The Skills API's advertised skill, then the parent's own `dfo` skill
    # (`test_public_mcp_skill`). `oda-concepts` is not advertised.
    assert [uri for uri in listed if uri.startswith("skill://")] == [
        "skill://oda-guide/SKILL.md",
        "skill://oda-guide/_manifest",
        "skill://dfo/SKILL.md",
        "skill://dfo/_manifest",
    ]
    assert isinstance(skill_md, mt.TextResourceContents)
    assert (skill_md.text, skill_md.mime_type) == (SKILL_MD, "text/markdown")
    assert isinstance(reference, mt.TextResourceContents)
    assert reference.text == SKILL_REFERENCE_MD
    assert loaded.is_error is False
    assert isinstance(loaded.content[0], mt.TextContent)
    # `get_methodology` reads past the front matter; the resource serves the file whole.
    body = SKILL_MD[len(frontmatter_block(SKILL_MD) or "") :].lstrip("\n")
    assert loaded.content[0].text.startswith(body)


@REVISIONS
@pytest.mark.parametrize(
    ("handler", "uri", "message"),
    [
        (
            skills_api,
            "skill://no-such-skill/SKILL.md",
            "skill_not_found: No skill has the id 'no-such-skill'.",
        ),
        (
            skills_api,
            "skill://oda-concepts/references/missing.md",
            "skill_resource_not_found: Skill 'oda-concepts' has no file "
            "'references/missing.md'; get_methodology lists its files.",
        ),
        (
            skills_unmounted,
            "skill://oda-concepts/_manifest",
            "capability_unavailable: This deployment serves no skills.",
        ),
        (
            skills_building,
            "skill://oda-concepts/SKILL.md",
            "service_unavailable: The skill catalogue is still loading; retry shortly.",
        ),
    ],
    ids=["unknown-skill", "unknown-file", "unmounted", "building"],
)
async def test_each_skills_api_refusal_reaches_an_outside_client_as_written(
    mode: str,
    revision: str,
    handler: Callable[[httpx2.Request], httpx2.Response],
    uri: str,
    message: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with skills_upstream(handler):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
        ):
            assert client.protocol_version == revision
            with pytest.raises(MCPError) as refused:
                await client.read_resource(uri)

    assert str(refused.value) == message


async def test_skills_list_and_skills_get_answer_through_the_combined_server(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    def entry(skill_id: str, **frontmatter: Any) -> dict[str, Any]:
        return {
            "uri": f"skill://{skill_id}/SKILL.md",
            "frontmatter": {"name": skill_id, "description": "Core ODA concepts.", **frontmatter},
            "resources": [
                {
                    "uri": f"skill://{skill_id}/SKILL.md",
                    "digest": "sha256:" + "a" * 64,
                    "size": len(SKILL_MD.encode()),
                },
                {
                    "uri": f"skill://{skill_id}/{SKILL_REFERENCE}",
                    "digest": "sha256:" + "b" * 64,
                    "size": len(SKILL_REFERENCE_MD.encode()),
                },
            ],
        }

    cache = {"ttlMs": SKILL_MAX_AGE_S * 1000, "cacheScope": "public"}

    with skills_upstream(skills_api):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="2026-07-28") as client,
        ):
            listed = await extension_request(client, "skills/list")
            got = await extension_request(client, "skills/get", uri="skill://oda-concepts/SKILL.md")

    # The parent's own `dfo` skill comes first (`test_public_mcp_skill`). `oda-concepts`
    # is not advertised, so skills/list leaves it out and skills/get serves it.
    [dfo, *skills] = listed.pop("skills")
    assert dfo["uri"] == "skill://dfo/SKILL.md"
    assert {**listed, "skills": skills} == {
        "resultType": "complete",
        "skills": [entry("oda-guide", **ADVERTISED)],
        **cache,
    }
    assert got == {"resultType": "complete", "skill": entry("oda-concepts"), **cache}


_TYPED_SKILL_MD = (
    "---\nname: oda-concepts\ndescription: Core ODA concepts.\nversion: 1.10\n"
    "metadata:\n  dfo-advertised: true\n---\n\n# ODA concepts\n"
)


def _typed_frontmatter_skills_api(request: httpx2.Request) -> httpx2.Response:
    """A Skills API holding one advertised skill, `_TYPED_SKILL_MD` and its real digest."""
    cache = {"cache-control": f"public, max-age={SKILL_MAX_AGE_S}"}
    manifest = {
        "path": "SKILL.md",
        "size": len(_TYPED_SKILL_MD.encode()),
        "digest": "sha256:" + hashlib.sha256(_TYPED_SKILL_MD.encode()).hexdigest(),
        "media_type": "text/markdown",
    }
    entry = {
        "id": "oda-concepts",
        "frontmatter": {
            "name": "oda-concepts",
            "description": "Core ODA concepts.",
            "version": "1.10",
            **ADVERTISED,
        },
        "frontmatter_text": _TYPED_SKILL_MD.split("\n\n", 1)[0] + "\n",
        "attached": True,
        "excluded": False,
        "resources": [manifest],
    }
    bodies = {
        "/api/skills": {"skills": [entry], "warnings": []},
        "/api/skills/oda-concepts": {**entry, "content_text": _TYPED_SKILL_MD},
        "/api/skills/oda-concepts/resources/SKILL.md": {
            "skill_id": "oda-concepts",
            **manifest,
            "content_text": _TYPED_SKILL_MD,
        },
        "/api/skills/healthz": {"status": "ok"},
    }
    if request.url.path in bodies:
        return httpx2.Response(200, json=bodies[request.url.path], headers=cache)
    return skills_refusal(404, "skill_not_found")


async def test_fastmcps_skills_client_reads_a_listed_skill_through_the_combined_server(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    # `read_skill` checks the downloaded `SKILL.md`'s parsed front matter against
    # the `skills/get` entry's, so the entries carry `version` and the mark as the
    # parse gives them.
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with skills_upstream(_typed_frontmatter_skills_api):
        async with (
            running_lifespan(app),
            Client(
                mounted_mcp_transport(app, COMBINED, token=TOKEN),
                mode="auto",
                extensions=[SkillsClientExtension()],
            ) as client,
        ):
            # The parent's own `dfo` skill comes first (`test_public_mcp_skill`).
            [_, listed] = await client.list_skills()
            skill = await client.read_skill("skill://oda-concepts/SKILL.md")

    assert listed.uri == "skill://oda-concepts/SKILL.md"
    assert skill.files == {"SKILL.md": _TYPED_SKILL_MD.encode()}
    assert skill.frontmatter.root["version"] == 1.1
    assert skill.frontmatter.root["metadata"] == {"dfo-advertised": True}
    assert listed.frontmatter.root == skill.frontmatter.root


@pytest.mark.parametrize(
    ("handler", "method", "uri", "code", "refusal"),
    [
        (
            skills_api,
            "skills/get",
            "skill://oda-concepts/_manifest",
            INVALID_PARAMS,
            "request_invalid",
        ),
        (
            skills_api,
            "skills/get",
            "skill://no-such-skill/SKILL.md",
            INVALID_PARAMS,
            "skill_not_found",
        ),
        (skills_unmounted, "skills/list", None, INTERNAL_ERROR, "capability_unavailable"),
        (
            skills_building,
            "skills/get",
            "skill://oda-concepts/SKILL.md",
            INTERNAL_ERROR,
            "service_unavailable",
        ),
    ],
    ids=["malformed-uri", "unknown-skill", "unmounted", "building"],
)
async def test_the_extension_fails_with_the_json_rpc_code_sep_2640_names(
    handler: Callable[[httpx2.Request], httpx2.Response],
    method: str,
    uri: str | None,
    code: int,
    refusal: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with skills_upstream(handler):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="2026-07-28") as client,
        ):
            with pytest.raises(MCPError) as refused:
                await extension_request(client, method, **({"uri": uri} if uri else {}))

    # The message leads with the refusal code data-mcp wrote, passed through as written.
    assert refused.value.code == code
    assert refused.value.message.startswith(f"{refusal}: ")
