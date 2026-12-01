"""The `dfo` skill (`harness.mcp_v2.skill`): generated from the S2 catalogue and served
on `/mcp/v2/` alone."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from harness.combined_mcp import build_combined_mcp
from harness.mcp_v2.catalogue import GLOSS, Catalogue, read_catalogue
from harness.mcp_v2.skill.generate import (
    DESCRIPTION,
    DESCRIPTION_MAX_CHARS,
    OPERATIONS_FILE,
    SkillBundle,
    build_skill,
    fill,
    worked_plans,
)
from harness.mcp_v2.skill.serve import SOURCE_SKILLS_UNAVAILABLE, DfoSkill, get_dfo_skill
from harness.mcp_v2.steps import validate_plan
from harness.public_parent import public_tool
from harness.server import create_app
from harness.settings import Settings
from mcp import types as mt

from .test_combined_mcp import (
    _SKILL_MD,
    TOKEN,
    _envelope,
    _extension_request,
    _skills_api,
    _skills_building,
    _skills_unmounted,
    _skills_upstream,
)
from .test_mcp_v2 import COMBINED, V2, _recorded_platform  # noqa: F401  # the autouse fixture

_DFO_SKILL_MD = "skill://dfo/SKILL.md"
_JSON_BLOCK = re.compile(r"```json\n(.*?)\n```", re.DOTALL)
_TEXT_BLOCK = re.compile(r"```\n(.*?)\n```", re.DOTALL)


@pytest.fixture
async def catalogue() -> Catalogue:
    combined = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))
    return await read_catalogue(combined, shape=public_tool)


@pytest.fixture
def bundle(catalogue: Catalogue) -> SkillBundle:
    return build_skill(catalogue)


def _printed_plans(bundle: SkillBundle) -> list[dict[str, Any]]:
    """Every `run_steps` argument object the skill prints in a JSON block."""
    text = "\n".join(file.text for file in bundle.files)
    blocks = [json.loads(block) for block in _JSON_BLOCK.findall(text)]
    return [block for block in blocks if "steps" in block]


async def test_every_worked_plan_the_skill_prints_validates(
    catalogue: Catalogue, bundle: SkillBundle
) -> None:
    printed = _printed_plans(bundle)

    assert printed == list(worked_plans().values())
    for plan in printed:
        _, problems = validate_plan(plan, catalogue=catalogue, ops=catalogue.ops)
        assert problems == []


async def test_a_plan_reading_a_bare_spec_id_would_fail_the_same_check(
    catalogue: Catalogue, bundle: SkillBundle
) -> None:
    """The check above can fail: the plan the prototype printed, a bare `spec_` id in
    `frame_ref`, refuses."""
    plan = _printed_plans(bundle)[0]
    plan["steps"][0]["args"]["frame_ref"] = plan["steps"][0]["args"]["frame_ref"]["spec_id"]

    _, problems = validate_plan(plan, catalogue=catalogue, ops=catalogue.ops)

    assert [problem["path"] for problem in problems] == ["steps[0].args.frame_ref"]


async def test_the_operation_tables_are_the_catalogues(
    catalogue: Catalogue, bundle: SkillBundle
) -> None:
    rows = re.findall(r"^\| `(\w+)` \| (.+) \|$", bundle.main.text, re.MULTILINE)
    operations = bundle.file(OPERATIONS_FILE)
    assert operations is not None
    signatures = next(
        block.splitlines()
        for block in _TEXT_BLOCK.findall(operations.text)
        if block.startswith("filter(")
    )

    assert rows == [(op, GLOSS[op]) for op in catalogue.ops]
    assert [op for op, _ in rows] == catalogue.run_steps_schema()["properties"]["steps"]["items"][
        "properties"
    ]["op"]["enum"]
    assert signatures == [catalogue.signature(op) for op in catalogue.ops]
    assert catalogue.types_line() in operations.text


def test_the_description_fits_a_digest_and_heads_skill_md(bundle: SkillBundle) -> None:
    assert len(DESCRIPTION) <= DESCRIPTION_MAX_CHARS
    assert f"\ndescription: {DESCRIPTION}\n" in bundle.main.text.split("\n---\n", 1)[0]
    assert '\n  dfo-advertised: "true"\n' in bundle.main.text


@pytest.mark.parametrize(
    ("values", "unfilled", "unused"),
    [({}, ["a"], []), ({"a": "1", "b": "2"}, [], ["b"])],
    ids=["unfilled", "unused"],
)
def test_a_template_and_its_parts_must_agree(
    values: dict[str, str], unfilled: list[str], unused: list[str]
) -> None:
    with pytest.raises(
        ValueError, match=re.escape(f"names {unfilled} unfilled and leaves {unused}")
    ):
        fill("{{a}}", values)


async def test_v2_advertises_and_serves_the_skill_and_mcp_does_not(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))
    surfaces: dict[str, dict[str, Any]] = {}

    with _skills_upstream(_skills_api):
        async with running_lifespan(app):
            for path in (V2, COMBINED):
                transport = mounted_mcp_transport(app, path, token=TOKEN)
                async with Client(transport, mode="2026-07-28") as client:
                    listed = await _extension_request(client, "skills/list")
                    surfaces[path] = {
                        "resources": [str(r.uri) for r in await client.list_resources()],
                        "skills": [entry["uri"] for entry in listed["skills"]],
                        "get_skill": await client.call_tool(
                            "get_skill", {"skill_id": "dfo"}, raise_on_error=False
                        ),
                        "other": await client.call_tool(
                            "get_skill", {"skill_id": "oda-concepts"}, raise_on_error=False
                        ),
                    }

    v2, combined = surfaces[V2], surfaces[COMBINED]
    assert v2["skills"] == [_DFO_SKILL_MD, "skill://oda-concepts/SKILL.md"]
    assert [uri for uri in v2["resources"] if uri.startswith("skill://")] == [
        "skill://oda-concepts/SKILL.md",
        "skill://oda-concepts/_manifest",
        _DFO_SKILL_MD,
        "skill://dfo/_manifest",
    ]
    assert not v2["get_skill"].is_error
    assert combined["skills"] == ["skill://oda-concepts/SKILL.md"]
    assert not any(uri.startswith("skill://dfo/") for uri in combined["resources"])
    assert _envelope(combined["get_skill"])["code"] == "skill_not_found"
    for surface in (v2, combined):
        assert surface["other"].content[0].text == _SKILL_MD


async def test_every_read_of_the_skill_on_v2_serves_the_same_text(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with _skills_upstream(_skills_api):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, V2, token=TOKEN), mode="2026-07-28") as client,
        ):
            [resource] = await client.read_resource(_DFO_SKILL_MD)
            [operations] = await client.read_resource(f"skill://dfo/{OPERATIONS_FILE}")
            loaded = await client.call_tool("get_skill", {"skill_id": "dfo"})
            file = await client.call_tool("get_skill", {"skill_id": "dfo", "path": "SKILL.md"})
            described = await client.call_tool("describe", {"ref": "skill:dfo"})
            got = await _extension_request(client, "skills/get", uri=_DFO_SKILL_MD)
            missing = await client.call_tool(
                "get_skill", {"skill_id": "dfo", "path": "references/none.md"}, raise_on_error=False
            )

    assert isinstance(resource, mt.TextResourceContents)
    assert isinstance(operations, mt.TextResourceContents)
    text = resource.text
    assert text.startswith("---\nname: dfo\n")
    assert file.content[0].text == text
    assert loaded.content[0].text.startswith(text)
    assert f'get_skill(skill_id="dfo", path=…):\n- {OPERATIONS_FILE}' in loaded.content[0].text
    assert described.content[0].text == loaded.content[0].text
    assert got["skill"]["resources"][0] == {
        "uri": _DFO_SKILL_MD,
        "digest": "sha256:" + hashlib.sha256(text.encode()).hexdigest(),
        "size": len(text.encode()),
    }
    assert got["skill"]["frontmatter"]["description"] == DESCRIPTION
    assert "## Worked plans" in operations.text
    assert _envelope(missing)["code"] == "skill_resource_not_found"


_INDEX_HEAD = "the digest is current."


def _index(loaded: str) -> list[str]:
    """The source-skill index lines of `get_skill`'s answer for the `dfo` skill."""
    section = loaded.split(_INDEX_HEAD, 1)[1].split("\n\nFiles in this skill", 1)[0]
    return section.strip().splitlines()


async def _loaded(skill: DfoSkill) -> str:
    result = await get_dfo_skill(skill, {"skill_id": "dfo"})
    assert not result.is_error
    [text, *_] = result.content
    assert isinstance(text, mt.TextContent)
    return text.text


@pytest.mark.parametrize("outage", [_skills_building, _skills_unmounted])
async def test_the_source_skill_index_is_the_skills_api_listing_and_an_outage_drops_it(
    catalogue: Catalogue,
    outage: Callable[..., Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The index names each skill `skills/list` names, by the first sentence of its
    description. While the listing is unavailable, each read serves the skill without
    the index and logs one warning; the next read after it answers has the index."""

    async def read() -> Catalogue:
        return catalogue

    skill = DfoSkill(catalogue=read)
    with caplog.at_level(logging.WARNING, logger="harness.mcp_v2.skill.serve"):
        with _skills_upstream(outage):
            down = await _loaded(skill)
        warned = [r.getMessage() for r in caplog.records if r.name.endswith("skill.serve")]
        with _skills_upstream(_skills_api):
            up = await _loaded(skill)

    assert warned == [SOURCE_SKILLS_UNAVAILABLE]
    assert _index(down) == []
    assert _index(up) == ["- `oda-concepts`: Core ODA concepts."]
