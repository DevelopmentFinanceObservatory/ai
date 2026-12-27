from __future__ import annotations

import hashlib
import json
from importlib.resources import files

import pytest
from common.service.holder import Holder
from data_mcp.settings import Settings, settings
from data_mcp.skills import client
from data_mcp.upstream import holder


def test_bundle_matches_public_provenance() -> None:
    bundle = files("data_mcp.skills").joinpath("guides")
    provenance = json.loads(bundle.joinpath("UPSTREAM.json").read_text(encoding="utf-8"))
    assert provenance["source"] == "https://github.com/DevelopmentFinanceObservatory/skills.git"
    assert provenance["revision"] == "93d116d571fc3ba18eebf3ebfdbd79a5a9be1a42"
    assert "oda-concepts/SKILL.md" in provenance["files"]
    assert "_internal/dfo-faq/SKILL.md" in provenance["files"]
    assert "LICENSE" in provenance["files"]
    for path, digest in provenance["files"].items():
        assert path.endswith(".md") or path == "LICENSE"
        assert hashlib.sha256(bundle.joinpath(path).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("enabled", ["local_skills_enabled", "v2_graph_enabled"])
async def test_local_guides_list_and_read_without_a_skills_upstream(
    monkeypatch: pytest.MonkeyPatch,
    enabled: str,
) -> None:
    if enabled == "v2_graph_enabled":
        for switch in ("V2_GRAPH_ENABLED", "V2_PRESENTATION_ENABLED", "V2_COMPONENTS_ENABLED"):
            monkeypatch.setenv(switch, "true")
    else:
        monkeypatch.setenv(enabled.upper(), "true")
    monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "live-refresh")
    settings.set(Settings())

    def no_upstream() -> None:
        pytest.fail("bundled guides must not call apis")

    monkeypatch.setattr(holder, "_holder", Holder(default_factory=no_upstream))
    catalogue = await client.fetch_skill_list()
    skill = await client.fetch_skill("oda-concepts")
    file = await client.fetch_skill_file("oda-concepts", "references/core-oda.md")

    listed = {entry.id for entry in catalogue.value.skills}
    assert "oda-concepts" in listed
    assert "dfo-faq" not in listed
    assert skill.value.resources[0].path == "SKILL.md"
    assert file.digest == next(
        resource.digest for resource in skill.value.resources if resource.path == file.path
    )
    assert file.size == len(file.content_text.encode())
    assert file.digest == "sha256:" + hashlib.sha256(file.content_text.encode()).hexdigest()

    with pytest.raises(client.SkillReadRefused) as missing:
        await client.fetch_skill_file("oda-concepts", "references/missing.md")
    assert missing.value.upstream_code == "skill_resource_not_found"

    with pytest.raises(client.SkillReadRefused) as private:
        await client.fetch_skill("dfo-faq")
    assert private.value.upstream_code == "skill_not_found"
    with pytest.raises(client.SkillReadRefused) as private_file:
        await client.fetch_skill_file("dfo-faq", "SKILL.md")
    assert private_file.value.upstream_code == "skill_not_found"

    with pytest.raises(client.SkillReadRefused):
        await client.fetch_skill_file("oda-concepts", "../LICENSE")
