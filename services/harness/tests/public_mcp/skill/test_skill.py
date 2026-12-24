"""The `dfo` skill (`harness.public_mcp.skill`): generated from the catalogue and served
on `/mcp`."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Mapping
from typing import Any

import httpx2
import pytest
from analysis_mcp.derive.compile import (
    Derive,
    DeriveRefusal,
    Reason,
    SourceFrame,
    VerbStep,
    compile_derive,
)
from analysis_mcp.derive.lines import Lines, column_word
from analysis_mcp.runner.verbs import op_spec_of
from common.materialisation.frame_ref import FrameRef
from data_mcp.skills.client import frontmatter_block
from data_mcp.skills.client import skill_entry as data_mcp_skill_entry
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from harness.public_mcp.catalogue import Catalogue, read_catalogue
from harness.public_mcp.combined import CHILDREN, build_combined_mcp
from harness.public_mcp.ops.executor import OpResult
from harness.public_mcp.server.middleware import public_tool
from harness.public_mcp.skill.generate import (
    DESCRIPTION,
    DESCRIPTION_MAX_CHARS,
    FRONTMATTER,
    OPERATIONS_FILE,
    SkillBundle,
    build_skill,
    example_frame,
    fill,
    worked_plans,
)
from harness.public_mcp.skill.serve import SOURCE_SKILL_SHADOWED, DfoSkill
from harness.public_mcp.tools.chart.reply import show_instruction
from harness.public_mcp.tools.steps.macros import macro_handlers
from harness.public_mcp.tools.steps.run import VersionFrame
from harness.public_mcp.tools.steps.validate import validate_plan
from harness.server import create_app
from harness.settings import Settings
from jsonschema import ValidationError
from mcp import types as mt
from presentation_mcp.tools import ViewSupport
from testkit import identity_v2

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


_PROVIDER, _RECIPIENT = "financingProvider", "financingRecipient"
_VERSION = {"identity_version": identity_v2.vector("no-family")["identity_version"]}
# The members each frame of the worked plans holds, by the search the plan names.
_EXAMPLE_FRAMES = {
    "oda-germany-kenya": {_PROVIDER: 1, _RECIPIENT: 1},
    "oda-all-donors-kenya": {_PROVIDER: 1, _RECIPIENT: 1},
    "oda-donors-kenya": {_PROVIDER: 30, _RECIPIENT: 1},
    "oda-africa-members": {_PROVIDER: 1, _RECIPIENT: 54},
}


class _Compiling:
    """Answers each verb by the definition the compiler writes for it, whose result a later
    call reads, and each `describe_frame` from the lines of the frame."""

    def __init__(self) -> None:
        self.refused: list[DeriveRefusal] = []
        self.derives: list[Derive] = []
        self.frames = {
            (ref["spec_id"], ref["content_version"]): SourceFrame(
                dataset_id=ref["spec_id"],
                version_id=ref["content_version"],
                lines=Lines(
                    keys=frozenset(map(column_word, sizes)),
                    single=frozenset(column_word(name) for name, n in sizes.items() if n == 1),
                    base=True,
                    unit="CurrencyUSD",
                ),
            )
            for ref, sizes in ((example_frame(name), s) for name, s in _EXAMPLE_FRAMES.items())
        }

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        frame = arguments["frame_ref"]
        if tool == "describe_frame":
            lines = self.frames[frame["spec_id"], frame["content_version"]].lines
            sides = {column_word(name): name for name in (_PROVIDER, _RECIPIENT)}
            dimensions = [
                {"name": sides[key], "values": [], "total_count": 1 + (key in lines.members)}
                for key in sorted(lines.keys)
            ]
            view = {"coverage": ["2015", "2023"], "dimensions": dimensions}
            return OpResult(op=tool, content=[], structured_content=view)
        ref = {"spec_id": f"spec_{len(self.derives):032x}", "content_version": "cv_" + "0" * 32}
        result = FrameRef(**ref)
        step = VerbStep(
            ref=result,
            op_spec=op_spec_of(tool, dict(arguments)),
            place_level=arguments.get("place_level"),
        )
        derive = compile_derive([step], frames=self.frames, result=result)
        if isinstance(derive, DeriveRefusal):
            self.refused.append(derive)
            return OpResult(op=tool, content=[], refusal={"message": derive.detail})
        self.derives.append(derive)
        self.frames[ref["spec_id"], ref["content_version"]] = SourceFrame(
            dataset_id=ref["spec_id"],
            version_id=ref["content_version"],
            lines=derive.lines,
            depth=derive.depth,
        )
        return OpResult(op=tool, content=[], frame_ref=ref)


async def _over_versions(frame: Mapping[str, str]) -> VersionFrame:
    return VersionFrame()


async def _compiled(plan: Mapping[str, Any]) -> _Compiling:
    """The calculations of `plan` compiled in order, each over the results before it."""
    executor = _Compiling()
    macros = macro_handlers(facts_of=_over_versions)
    made: dict[str, Mapping[str, str]] = {}
    for step in plan["steps"]:
        if step["op"] == "chart":
            continue
        arguments = {
            name: made[value] if isinstance(value, str) and value in made else value
            for name, value in step["args"].items()
        }
        if step["op"] in macros:
            result = await macros[step["op"]](arguments, executor)
        else:
            result = await executor.call(step["op"], arguments)
        if result.frame_ref is None:
            break
        made[step["id"]] = result.frame_ref
    return executor


async def test_every_calculation_of_the_worked_plans_compiles(bundle: SkillBundle) -> None:
    for plan in _printed_plans(bundle):
        calculations = [step for step in plan["steps"] if step["op"] != "chart"]
        executor = await _compiled(plan)

        assert executor.refused == []
        assert len(executor.derives) >= len(calculations) > 0
        for derive in executor.derives:
            identity_v2.validate(_VERSION | derive.body["derive"])


async def test_place_level_is_refused_as_the_skill_says(bundle: SkillBundle) -> None:
    operations = bundle.file(OPERATIONS_FILE)
    assert operations is not None
    assert "`place_level`, as an argument or as a `filter` predicate, is not available" in (
        operations.text
    )
    [plan] = [p for p in _printed_plans(bundle) if p["steps"][0]["op"] == "total_by"]
    plan["steps"][0]["args"]["place_level"] = "Country"

    [refusal] = (await _compiled(plan)).refused

    assert refusal.reason == Reason.PLACE_LEVEL


@pytest.mark.xfail(
    strict=True,
    raises=ValidationError,
    reason="The contract has no filter by place level. When it has, the compiler writes one "
    "(`analysis_mcp.derive.compile.Reason.PLACE_LEVEL`) and `operations.md.in` offers it.",
)
def test_the_contract_filters_by_place_level() -> None:
    where = {"column": "recipient", "place_level": "Country"}
    step = {"as": "step0", "op": "filter", "input": "in0", "where": where}
    inputs = {"in0": example_frame("oda-africa-members")["spec_id"]}
    identity_v2.validate(_VERSION | {"inputs": inputs, "steps": [step]})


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


async def test_the_operation_signatures_are_the_catalogues(
    catalogue: Catalogue, bundle: SkillBundle
) -> None:
    operations = bundle.file(OPERATIONS_FILE)
    assert operations is not None
    signatures = next(
        block.splitlines()
        for block in _TEXT_BLOCK.findall(operations.text)
        if block.startswith("filter(")
    )

    assert signatures == [catalogue.signature(op) for op in catalogue.ops]
    assert (
        list(catalogue.ops)
        == catalogue.run_steps_schema()["properties"]["steps"]["items"]["properties"]["op"]["enum"]
    )
    assert catalogue.types_line() in operations.text


# `SKILL.md` as served, pinned so a change to its prose or front matter is deliberate.
_SKILL_MD_DIGEST = "sha256:552c2106b82d959b08ea9ba913f20bf453091d39dcc8f734744390c6d6964b9b"
_SKILL_MD_MAX_CHARS = 1600


async def test_skill_md_is_its_pinned_prose_and_its_front_matter_parses(
    bundle: SkillBundle,
) -> None:
    """`SKILL.md` stays short, names no generated part, and reads as data-mcp's skill
    helpers read a Skills API skill's front matter."""
    without_chart = build_skill(await read_catalogue(CHILDREN, shape=public_tool, chart=None))

    assert len(bundle.main.text) < _SKILL_MD_MAX_CHARS
    assert bundle.main.digest == _SKILL_MD_DIGEST
    assert without_chart.main == bundle.main
    assert data_mcp_skill_entry(bundle.as_skill())["frontmatter"] == FRONTMATTER


@pytest.mark.parametrize("native", [False, True])
async def test_the_chart_tool_and_the_skill_say_how_long_a_repeat_returns_one_chart(
    native: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dfo-apis replays a `/v2` create for 24 hours, so a promise past that is made only
    with `V2_COMPONENTS_ENABLED` off."""
    if native:
        monkeypatch.setenv("V2_COMPONENTS_ENABLED", "true")
        monkeypatch.setenv("LIVE_REFRESH_PRINCIPAL", "principal-secret")
    read = await read_catalogue(CHILDREN, shape=public_tool)
    (operations,) = [f for f in build_skill(read).files if f.path == OPERATIONS_FILE]
    async with Client(build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}

    description = tools["chart"].description
    assert description is not None
    for text in (description, operations.text, show_instruction(ViewSupport.DECLARED)):
        assert "returns the same chart" in text
        assert ("24 hours" in text) is native
    hints = {name: tool.annotations.idempotent_hint for name, tool in tools.items()}
    assert (hints["chart"], hints["run_steps"]) == (not native, not native)
    assert hints["get_data"] is True


def test_the_description_fits_a_digest_and_heads_skill_md(bundle: SkillBundle) -> None:
    assert len(DESCRIPTION) <= DESCRIPTION_MAX_CHARS
    assert f"\ndescription: {json.dumps(DESCRIPTION)}\n" in bundle.main.text.split("\n---\n", 1)[0]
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
            loaded = await client.call_tool("describe", {"ref": "skill:dfo"})
            file = await client.call_tool("describe", {"ref": "skill:dfo/SKILL.md"})
            got = await extension_request(client, "skills/get", uri=_DFO_SKILL_MD)
            missing = await client.call_tool(
                "describe", {"ref": "skill:dfo/references/none.md"}, raise_on_error=False
            )
            # `get_methodology` reads the methodology guides alone, and names the call
            # that reads this one.
            refused = await client.call_tool(
                "get_methodology", {"skill_id": "dfo"}, raise_on_error=False
            )

    assert isinstance(resource, mt.TextResourceContents)
    assert isinstance(operations, mt.TextResourceContents)
    text = resource.text
    assert text.startswith("---\nname: dfo\n")
    assert file.content[0].text == text
    assert loaded.content[0].text.startswith(text)
    assert f'describe(ref="skill:dfo/…"):\n- {OPERATIONS_FILE}' in loaded.content[0].text
    assert got["skill"]["resources"][0] == {
        "uri": _DFO_SKILL_MD,
        "digest": "sha256:" + hashlib.sha256(text.encode()).hexdigest(),
        "size": len(text.encode()),
    }
    assert got["skill"]["frontmatter"]["description"] == DESCRIPTION
    assert "## Worked plans" in operations.text
    assert envelope_of(missing)["code"] == "skill_resource_not_found"
    assert envelope_of(refused)["code"] == "request_invalid"
    assert envelope_of(refused)["retry_mode"] == "correct_and_retry"
    assert envelope_of(refused)["fix"]["tool"] == "get_methodology"
    assert 'describe(ref="skill:dfo")' in refused.content[0].text


async def test_the_skill_is_built_again_when_the_server_reads_a_new_catalogue(
    catalogue: Catalogue,
) -> None:
    """A restart reads the catalogue again, as with or without `chart`, and the skill's
    reference follows it."""
    without_chart = await read_catalogue(CHILDREN, shape=public_tool, chart=None)
    read = [catalogue]

    async def current() -> Catalogue:
        return read[0]

    skill = DfoSkill(catalogue=current)
    first = await skill.bundle()
    kept = await skill.bundle()
    read[0] = without_chart
    rebuilt = await skill.bundle()

    assert kept is first
    assert rebuilt == build_skill(without_chart) != first
