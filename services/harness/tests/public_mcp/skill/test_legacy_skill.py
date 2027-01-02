"""The public DFO skill when the rollback Skills API shares its catalogue."""

import logging
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from data_mcp.skills.client import frontmatter_block
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from harness.public_mcp.skill.serve import SOURCE_SKILL_SHADOWED
from harness.server import create_app
from harness.settings import Settings

from ...support.public_mcp.public_mcp_server import (
    COMBINED,
    TOKEN,
    serve_recorded_release,  # noqa: F401 -- autouse fixture
)
from ...support.public_mcp.public_mcp_skills import (
    SKILL_CATALOGUE,
    SKILL_MD,
    SKILL_REFERENCE,
    SKILL_REFERENCE_MD,
    extension_request,
    skill_entry,
    skills_api,
    skills_upstream,
)
from .test_skill import _DFO_SKILL_MD, _assert_chart_repeat_window


@pytest.fixture(autouse=True)
def _rollback_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    for switch in (
        "V2_GRAPH_ENABLED",
        "V2_PRESENTATION_ENABLED",
        "V2_COMPONENTS_ENABLED",
        "LOCAL_SKILLS_ENABLED",
    ):
        monkeypatch.setenv(switch, "false")


async def test_chart_and_skill_describe_the_rollback_repeat_window() -> None:
    await _assert_chart_repeat_window(native=False)


async def test_mcp_advertises_and_serves_the_skill_beside_the_skills_api_ones(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with skills_upstream(skills_api):
        async with running_lifespan(app):
            transport = mounted_mcp_transport(app, COMBINED, token=TOKEN)
            async with Client(transport, mode="2026-07-28") as client:
                listed = await extension_request(client, "skills/list")
                resources = [str(r.uri) for r in await client.list_resources()]
                loaded = await client.call_tool("describe", {"ref": "skill:dfo"})
                other = await client.call_tool(
                    "get_methodology", {"skill_id": "oda-concepts"}, raise_on_error=False
                )

    # The Skills API's listings name its advertised skill, `oda-guide`, alone; its
    # `oda-concepts` still reads by id.
    assert [entry["uri"] for entry in listed["skills"]] == [
        _DFO_SKILL_MD,
        "skill://oda-guide/SKILL.md",
    ]
    assert [uri for uri in resources if uri.startswith("skill://")] == [
        "skill://oda-guide/SKILL.md",
        "skill://oda-guide/_manifest",
        _DFO_SKILL_MD,
        "skill://dfo/_manifest",
    ]
    assert not loaded.is_error
    # `get_methodology` reads past the front matter, and its file list names the call
    # under the name `/mcp` lists.
    body = SKILL_MD[len(frontmatter_block(SKILL_MD) or "") :].lstrip("\n")
    assert other.content[0].text == (
        f"{body}\n"
        'Files in this skill; read one with get_methodology(skill_id="oda-concepts", path=…):\n'
        f"- {SKILL_REFERENCE} ({len(SKILL_REFERENCE_MD.encode())} B)"
    )


async def test_a_skills_api_skill_named_dfo_is_listed_once_as_the_parents(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
    caplog: pytest.LogCaptureFixture,
    logging_configured: None,
) -> None:
    def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/api/skills":
            dfo = skill_entry("dfo", attached=False, advertised=True)
            dfo["frontmatter_text"] = dfo["frontmatter_text"].replace("oda-concepts", "dfo")
            catalogue = [*SKILL_CATALOGUE, dfo]
            return httpx2.Response(
                200,
                json={"skills": catalogue, "warnings": []},
                headers={"cache-control": "public, max-age=60"},
            )
        return skills_api(request)

    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with (
        caplog.at_level(logging.WARNING, logger="harness.public_mcp.skill.serve"),
        skills_upstream(upstream),
    ):
        async with running_lifespan(app):
            transport = mounted_mcp_transport(app, COMBINED, token=TOKEN)
            async with Client(transport, mode="2026-07-28") as client:
                listed = await extension_request(client, "skills/list")
                resources = [str(r.uri) for r in await client.list_resources()]

    uris = [entry["uri"] for entry in listed["skills"]]
    assert uris.count(_DFO_SKILL_MD) == 1
    assert uris[0] == _DFO_SKILL_MD
    assert [uri for uri in resources if uri.startswith("skill://dfo/")] == [
        _DFO_SKILL_MD,
        "skill://dfo/_manifest",
    ]
    assert SOURCE_SKILL_SHADOWED in [r.getMessage() for r in caplog.records]
