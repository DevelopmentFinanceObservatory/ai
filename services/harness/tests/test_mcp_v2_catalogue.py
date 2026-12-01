"""The S2 catalogue (`harness.mcp_v2.catalogue`), read from the combined server's
mounted children as `public_tool` lists them."""

import copy
from typing import Any

import jsonschema
import pytest
import tiktoken
from fastmcp import FastMCP
from harness.combined_mcp import build_combined_mcp
from harness.mcp_v2.catalogue import (
    MACROS,
    OPS,
    VERBS,
    Catalogue,
    compact_json,
    first_sentence,
    read_catalogue,
)
from harness.public_parent import public_tool
from harness.settings import Settings

# The seven S2 tools' `tools/list`, in o200k tokens, as the facade counted it: compact
# JSON of the whole list, titles and annotations included. The facade's S2 list was
# 3,762 after its last amendment; the bound leaves room for the mounted tools' growth.
S2_LIST_TOKEN_BOUND = 4_200


@pytest.fixture
def combined() -> FastMCP:
    return build_combined_mcp(settings=Settings(mcp_api_token="test-token"))


@pytest.fixture
async def catalogue(combined: FastMCP) -> Catalogue:
    return await read_catalogue(combined, shape=public_tool)


def _without_goal(schema: dict[str, Any]) -> dict[str, Any]:
    schema = copy.deepcopy(schema)
    schema["properties"].pop("goal", None)
    schema["required"] = [name for name in schema.get("required", []) if name != "goal"]
    return schema


@pytest.mark.parametrize("op", VERBS)
async def test_a_verb_schema_is_its_childs_public_schema_less_goal(
    op: str, combined: FastMCP, catalogue: Catalogue
) -> None:
    tools = {tool.name: tool for tool in await combined.list_tools(run_middleware=False)}

    assert catalogue.op_schema(op) == _without_goal(public_tool(tools[op]).parameters)


async def test_the_children_list_goal_so_hiding_it_changes_a_schema(combined: FastMCP) -> None:
    tools = await combined.list_tools(run_middleware=False)

    assert any("goal" in public_tool(tool).parameters["properties"] for tool in tools)


async def test_the_compare_signature_names_on(catalogue: Catalogue) -> None:
    assert "on?: " in catalogue.signature("compare")


async def test_the_s2_tool_list_stays_within_its_token_bound(catalogue: Catalogue) -> None:
    encoding = tiktoken.get_encoding("o200k_base")
    tools = catalogue.tools_list()

    counted = {tool["name"]: len(encoding.encode(compact_json(tool))) for tool in tools}
    total = len(encoding.encode(compact_json(tools)))

    assert [tool["name"] for tool in tools] == [
        "search",
        "get_data",
        "run_steps",
        "chart",
        "describe",
        "get_skill",
        "export_data",
    ]
    assert total <= S2_LIST_TOKEN_BOUND, counted


async def test_run_steps_names_every_op_and_no_get_data(catalogue: Catalogue) -> None:
    schema = catalogue.run_steps_schema()
    enum = schema["properties"]["steps"]["items"]["properties"]["op"]["enum"]
    description = catalogue.run_steps_description()

    assert enum == list(OPS)
    assert "get_data" not in enum
    assert all(f"\n{op}(" in description for op in OPS)
    assert {*VERBS, *MACROS} < set(enum)


async def test_a_macro_takes_its_window_and_place_level_from_the_live_schemas(
    catalogue: Catalogue,
) -> None:
    growth = catalogue.op_schema("growth")["properties"]
    rank = catalogue.op_schema("rank")["properties"]

    assert catalogue.op_schema("change_over")["properties"]["window_end"] == growth["window_end"]
    assert catalogue.op_schema("top_n")["properties"]["place_level"] == rank["place_level"]


@pytest.mark.parametrize(
    ("op", "args", "valid"),
    [
        ("top_n", {"frame_ref": "ops_" + "0" * 32, "by": "recipient", "n": 5}, True),
        ("top_n", {"frame_ref": "ops_" + "0" * 32, "by": "recipient", "limit": 5}, False),
        ("change_over", {"frame_ref": "ops_" + "0" * 32, "window_start": "2019"}, False),
        ("total_by", {"frame_ref": {"spec_id": "spec_x"}, "by": ["donor"]}, True),
    ],
)
async def test_macro_args_are_checked_against_the_declared_models(
    op: str, args: dict[str, Any], valid: bool, catalogue: Catalogue
) -> None:
    validator = jsonschema.Draft202012Validator(catalogue.op_schema(op))

    assert validator.is_valid(args) is valid


async def test_a_missing_verb_stops_the_build(combined: FastMCP) -> None:
    tools = await combined.list_tools(run_middleware=False)

    with pytest.raises(ValueError, match="rank"):
        Catalogue.from_public_tools(tool for tool in tools if tool.name != "rank")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "The country, e.g. Kenya, whose aid is read. More.",
            "The country, e.g. Kenya, whose aid is read.",
        ),
        ("Aid from the U.S. to Kenya. Later words.", "Aid from the U.S. to Kenya."),
        (
            "Aid to the U.K. and the E.U. since 2010; other words.",
            "Aid to the U.K. and the E.U. since 2010;",
        ),
        ("Plain. Next.", "Plain."),
        ("one two three four", "one two ..."),
    ],
)
def test_first_sentence_does_not_end_at_an_abbreviation(text: str, expected: str) -> None:
    cap = 2 if expected.endswith("...") else 22

    assert first_sentence(text, cap=cap) == expected
