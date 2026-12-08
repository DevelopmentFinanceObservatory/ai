"""The `dfo` skill (`harness.public_mcp.skill`): generated from the catalogue and served
on `/mcp`."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from typing import Any

import httpx2
import pytest
from data_mcp.skills.client import frontmatter_block
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from harness.public_mcp.catalogue import GLOSS, Catalogue, read_catalogue
from harness.public_mcp.combined import CHILDREN
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.skill.generate import (
    DESCRIPTION,
    DESCRIPTION_MAX_CHARS,
    OPERATIONS_FILE,
    SkillBundle,
    build_skill,
    fill,
    worked_plans,
)
from harness.public_mcp.skill.serve import (
    MAX_AGE_S,
    SOURCE_SKILL_SHADOWED,
    SOURCE_SKILLS_UNAVAILABLE,
    DfoSkill,
    get_dfo_skill,
)
from harness.public_mcp.tools.steps.validate import validate_plan
from harness.server import create_app
from harness.settings import Settings
from mcp import types as mt

from ...support.public_mcp.public_mcp_server import (  # noqa: F401  # fixtures
    COMBINED,
    TOKEN,
    envelope_of,
    serve_recorded_release,
)
from ...support.public_mcp.public_mcp_skills import (
    SKILL_CATALOGUE,
    SKILL_MD,
    SKILL_REFERENCE,
    SKILL_REFERENCE_MD,
    extension_request,
    skill_entry,
    skills_api,
    skills_building,
    skills_unmounted,
    skills_upstream,
)

_DFO_SKILL_MD = "skill://dfo/SKILL.md"
_JSON_BLOCK = re.compile(r"```json\n(.*?)\n```", re.DOTALL)
_TEXT_BLOCK = re.compile(r"```\n(.*?)\n```", re.DOTALL)


@pytest.fixture
async def catalogue() -> Catalogue:
    return await read_catalogue(CHILDREN, shape=public_tool)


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
    """The check above can fail: the first plan the skill prints, a bare `spec_` id in
    `frame_ref`, refuses."""
    plan = _printed_plans(bundle)[0]
    plan["steps"][0]["args"]["frame_ref"] = plan["steps"][0]["args"]["frame_ref"]["spec_id"]

    _, problems = validate_plan(plan, catalogue=catalogue, ops=catalogue.ops)

    assert [(problem["field"], problem["code"]) for problem in problems] == [
        ("args.frame_ref", "frame_ref_incomplete")
    ]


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
                loaded = await client.call_tool(
                    "get_skill", {"skill_id": "dfo"}, raise_on_error=False
                )
                other = await client.call_tool(
                    "get_skill", {"skill_id": "oda-concepts"}, raise_on_error=False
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
    # `get_skill` reads past the front matter.
    body = SKILL_MD[len(frontmatter_block(SKILL_MD) or "") :].lstrip("\n")
    assert other.content[0].text == (
        f"{body}\n"
        'Files in this skill; read one with get_skill(skill_id="oda-concepts", path=…):\n'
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


async def test_every_read_of_the_skill_serves_the_same_text(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    with skills_upstream(skills_api):
        async with (
            running_lifespan(app),
            Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="2026-07-28") as client,
        ):
            [resource] = await client.read_resource(_DFO_SKILL_MD)
            [operations] = await client.read_resource(f"skill://dfo/{OPERATIONS_FILE}")
            loaded = await client.call_tool("get_skill", {"skill_id": "dfo"})
            file = await client.call_tool("get_skill", {"skill_id": "dfo", "path": "SKILL.md"})
            described = await client.call_tool("describe", {"ref": "skill:dfo"})
            got = await extension_request(client, "skills/get", uri=_DFO_SKILL_MD)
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
    assert envelope_of(missing)["code"] == "skill_resource_not_found"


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


def _skills_unlisted(request: httpx2.Request) -> httpx2.Response:
    """A Skills API whose listing names no skill."""
    return httpx2.Response(200, json={"skills": [], "warnings": []})


async def test_the_source_skill_index_is_read_again_once_a_build_is_max_age_old(
    catalogue: Catalogue,
) -> None:
    """The Skills API's listing changes without a deploy, so a build is kept only as
    long as a `skills/list` caller may keep the entry; an outage then keeps it."""
    now = [0.0]

    async def read() -> Catalogue:
        return catalogue

    skill = DfoSkill(catalogue=read, clock=lambda: now[0])
    with skills_upstream(skills_api):
        first = await _loaded(skill)
    with skills_upstream(skills_building):
        now[0] = MAX_AGE_S - 1
        kept = await _loaded(skill)
    with skills_upstream(_skills_unlisted):
        now[0] = MAX_AGE_S
        reread = await _loaded(skill)

    assert _index(first) == _index(kept) == ["- `oda-concepts`: Core ODA concepts."]
    assert _index(reread) == []


@pytest.mark.parametrize("outage", [skills_building, skills_unmounted])
async def test_the_source_skill_index_is_the_skills_api_listing_and_an_outage_drops_it(
    catalogue: Catalogue,
    outage: Callable[..., Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The index names each skill of the Skills API's listing that search can name
    (`SkillSummary.searchable`), by the first sentence of its description. While the listing is unavailable, each read serves the skill without
    the index and logs one warning; the next read after it answers has the index."""

    async def read() -> Catalogue:
        return catalogue

    skill = DfoSkill(catalogue=read)
    with caplog.at_level(logging.WARNING, logger="harness.public_mcp.skill.serve"):
        with skills_upstream(outage):
            down = await _loaded(skill)
        warned = [r.getMessage() for r in caplog.records if r.name.endswith("skill.serve")]
        with skills_upstream(skills_api):
            up = await _loaded(skill)

    assert warned == [SOURCE_SKILLS_UNAVAILABLE]
    assert _index(down) == []
    assert _index(up) == ["- `oda-concepts`: Core ODA concepts."]
