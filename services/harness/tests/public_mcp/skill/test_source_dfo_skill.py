"""A packaged source guide that takes the id of the `dfo` skill `/mcp` generates."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from data_mcp.skills import client as skills_client
from fastmcp import Client
from harness.public_mcp.combined import build_combined_mcp
from harness.public_mcp.skill.serve import SOURCE_SKILL_SHADOWED
from harness.settings import Settings

from ...support.public_mcp.public_mcp_skills import extension_request

pytestmark = pytest.mark.usefixtures("native_readers")

_SKILL_MD = (
    "---\nname: dfo\ndescription: A source guide.\n"
    'metadata:\n  dfo-advertised: "true"\n---\n\n# Another dfo\n'
)


@pytest.fixture
def source_dfo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """data-mcp packages one advertised guide, whose id is `dfo`."""
    guide = tmp_path / "guides" / "dfo" / "SKILL.md"
    guide.parent.mkdir(parents=True)
    guide.write_text(_SKILL_MD)
    monkeypatch.setattr(skills_client, "files", lambda _package: tmp_path)
    skills_client._guide_bundle.cache_clear()
    yield
    skills_client._guide_bundle.cache_clear()


@pytest.mark.usefixtures("source_dfo", "logging_configured")
async def test_a_source_guide_named_dfo_is_listed_once_as_the_servers_own(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="harness.public_mcp.skill.serve"):
        async with Client(build_combined_mcp(settings=Settings()), mode="2026-07-28") as client:
            listed = await extension_request(client, "skills/list")
            resources = [str(resource.uri) for resource in await client.list_resources()]
            (read,) = await client.read_resource("skill://dfo/SKILL.md")

    assert [entry["uri"] for entry in listed["skills"]] == ["skill://dfo/SKILL.md"]
    assert [uri for uri in resources if uri.startswith("skill://dfo/")] == [
        "skill://dfo/SKILL.md",
        "skill://dfo/_manifest",
    ]
    assert "# Another dfo" not in read.text
    assert SOURCE_SKILL_SHADOWED in [record.getMessage() for record in caplog.records]
