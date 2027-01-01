from __future__ import annotations

import copy
import json
import logging
import os
from pathlib import Path
from typing import Any

import httpx2
import pytest
from analysis_mcp import server
from analysis_mcp.frames.seed import SeededFixtures, seed_fixture_store
from analysis_mcp.runner import verbs
from analysis_mcp.runner.verbs import FOLLOWS_TREE
from analysis_mcp.server import _build_store, _lifespan, _with_internal_error_backstop, mcp
from analysis_mcp.settings import Settings
from analysis_mcp.summary.result import IMPLEMENTATION_VERSIONS, VERB_OUTPUT_SCHEMA
from analysis_mcp.tools import aggregate as tools_aggregate
from analysis_mcp.tools import calculate as tools_calculate
from analysis_mcp.tools import compare as tools_compare
from analysis_mcp.tools import filter as tools_filter
from analysis_mcp.tools import growth as tools_growth
from analysis_mcp.tools import join as tools_join
from analysis_mcp.tools import quotient_of as tools_quotient_of
from analysis_mcp.tools import rank as tools_rank
from analysis_mcp.tools import share_of as tools_share_of
from analysis_mcp.tools import sum_of as tools_sum_of
from analysis_mcp.tools.aggregate import aggregate
from analysis_mcp.tools.calculate import CALCULATE_VERSION
from analysis_mcp.tools.compare import compare
from common.materialisation.records import record_lookup
from common.materialisation.records.record_lookup import aclose_record_lookup, install_record_lookup
from common.materialisation.stores.holder import get_store, set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.mcp import refusal as refusal_module
from common.mcp.declaration import declared_tool
from common.moves import jev
from fastmcp import Client, FastMCP
from fastmcp.tools import Tool


@pytest.fixture
async def handles(monkeypatch: pytest.MonkeyPatch) -> SeededFixtures:
    store = InMemoryMaterialisationStore()
    seeded = await seed_fixture_store(store)

    async def _stub_build_store(_settings: object) -> InMemoryMaterialisationStore:
        return store

    monkeypatch.setattr(server, "_build_store", _stub_build_store)
    return seeded


async def test_every_verb_declares_its_implementation_version_and_output_schema() -> None:
    """A client-facing `list_tools()` dereferences `$ref` and `$defs`, so this reads the registered
    tools.
    """
    tools = {tool.name: tool for tool in await mcp.list_tools(run_middleware=False)}
    calculation_tool = tools.pop("calculate")

    assert calculation_tool.version == CALCULATE_VERSION
    assert calculation_tool.output_schema == VERB_OUTPUT_SCHEMA
    assert set(tools) == set(IMPLEMENTATION_VERSIONS)
    for tool in tools.values():
        assert tool.version == IMPLEMENTATION_VERSIONS[tool.name]
        assert tool.output_schema == VERB_OUTPUT_SCHEMA


@pytest.mark.parametrize(
    "calls",
    [
        [{"tool": "aggregate", "arguments": {"frame_ref": {"call": 0}, "aggregation": "sum"}}],
        [{"tool": "describe", "arguments": {}}],
        [{"tool": "aggregate", "arguments": {"aggregation": "sum"}}],
    ],
    ids=["a-call-reading-itself", "no-verb", "no-frame"],
)
async def test_calculate_refuses_calls_that_form_no_calculation(
    calls: list[dict[str, Any]],
) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool("calculate", {"calls": calls}, raise_on_error=False)

    assert result.is_error is True
    assert result.structured_content["code"] == "op_spec_invalid"


async def test_entity_parameter_schema_declares_an_optional_object() -> None:
    """As a real MCP client receives it, with no null branch (`common.mcp.declaration`)."""
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}

    for tool_name, params in (
        ("compare", ("left_entity", "right_entity")),
        ("share_of", ("numerator_entity", "denominator_entity")),
    ):
        schema = tools[tool_name].input_schema
        for param in params:
            prop = schema["properties"][param]
            assert (prop["type"], prop["additionalProperties"]) == ("object", {"type": "string"})
            assert "anyOf" not in prop
            assert "default" not in prop
            assert param not in schema.get("required", [])


async def test_build_store_does_not_seed_by_default() -> None:
    store = await _build_store(Settings())

    assert store._entries == {}


async def test_build_store_seeds_fixtures_when_the_flag_is_enabled() -> None:
    store = await _build_store(Settings(seed_fixture_frames=True))

    assert len(store._entries) == 8


async def test_build_store_forwards_settings_to_the_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    calls: list[dict[str, object]] = []

    def _fake_build_store(**kwargs: object) -> object:
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(server, "build_store", _fake_build_store)

    store = await _build_store(
        Settings(frame_store_bucket="my-bucket", frame_store_verify_content_version=True)
    )

    assert store is sentinel
    assert calls[0]["bucket_name"] == "my-bucket"
    assert calls[0]["verify_content_version_on_read"] is True
    assert "derive_content_version" not in calls[0]


async def test_build_store_never_seeds_a_store_the_factory_did_not_build_in_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = object()
    seed_calls: list[object] = []

    async def _fake_seed(store: object) -> dict[str, object]:
        seed_calls.append(store)
        return {}

    monkeypatch.setattr(server, "build_store", lambda **_kwargs: sentinel)
    monkeypatch.setattr(server, "seed_fixture_store", _fake_seed)

    store = await _build_store(Settings(frame_store_bucket="my-bucket", seed_fixture_frames=True))

    assert store is sentinel
    assert seed_calls == []


async def test_lifespan_installs_a_store_when_none_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = InMemoryMaterialisationStore()

    async def _stub_build_store(_settings: object) -> InMemoryMaterialisationStore:
        return sentinel

    monkeypatch.setattr(server, "_build_store", _stub_build_store)

    async with _lifespan(mcp):
        assert get_store() is sentinel


async def test_lifespan_closes_the_jev_client(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _stub_build_store(_settings: object) -> InMemoryMaterialisationStore:
        return InMemoryMaterialisationStore()

    monkeypatch.setattr(server, "_build_store", _stub_build_store)

    async with _lifespan(mcp):
        client = await jev._shared_client()

    assert client.is_closed


async def test_lifespan_closes_the_store_when_the_jev_close_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    async def _stub_build_store(_settings: object) -> InMemoryMaterialisationStore:
        return InMemoryMaterialisationStore()

    async def _failing_jev_close() -> None:
        raise RuntimeError("jev")

    async def _recording_store_close() -> None:
        closed.append("store")

    monkeypatch.setattr(server, "_build_store", _stub_build_store)
    monkeypatch.setattr(server, "aclose_jev_client", _failing_jev_close)
    monkeypatch.setattr(server, "aclose_store", _recording_store_close)

    with pytest.raises(RuntimeError, match="jev"):
        async with _lifespan(mcp):
            pass

    assert closed == ["store"]


@pytest.mark.parametrize("installed_before", [False, True], ids=["installs", "shared"])
@pytest.mark.parametrize("bucket", [None, "my-bucket"], ids=["no-bucket", "bucket"])
async def test_lifespan_closes_the_record_lookup_only_when_no_other_service_holds_it(
    monkeypatch: pytest.MonkeyPatch, installed_before: bool, bucket: str | None
) -> None:
    async def _stub_build_store(_settings: object) -> InMemoryMaterialisationStore:
        return InMemoryMaterialisationStore()

    monkeypatch.setattr(server, "_build_store", _stub_build_store)
    if bucket is None:
        monkeypatch.delenv("FRAME_STORE_BUCKET", raising=False)
    else:
        monkeypatch.setenv("FRAME_STORE_BUCKET", bucket)
    if installed_before:
        install_record_lookup(base_url="http://apis.test", names_frames=False)
    earlier = record_lookup._installed.client
    try:
        async with _lifespan(mcp):
            during = record_lookup._installed.client
            names_frames = record_lookup._installed.names_frames
        after = record_lookup._installed.client
    finally:
        await aclose_record_lookup()

    assert during is not None
    assert names_frames is (bucket is not None)
    assert (during is earlier) is installed_before
    assert after is earlier
    assert (after is None) is not installed_before


async def test_lifespan_is_a_no_op_when_a_store_is_already_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """data-mcp's lifespan may have installed a store first. Building another would also seed
    fixtures.
    """
    already_installed = InMemoryMaterialisationStore()
    set_store(already_installed)
    build_calls: list[object] = []

    async def _stub_build_store(settings: object) -> InMemoryMaterialisationStore:
        build_calls.append(settings)
        return InMemoryMaterialisationStore()

    monkeypatch.setattr(server, "_build_store", _stub_build_store)

    async with _lifespan(mcp):
        assert get_store() is already_installed

    assert build_calls == []


_IN_PROCESS_TWINS = {
    "aggregate": tools_aggregate.aggregate,
    "compare": tools_compare.compare,
    "growth": tools_growth.growth,
    "rank": tools_rank.rank,
    "share_of": tools_share_of.share_of,
    "join": tools_join.join,
    "filter": tools_filter.filter_verb,
    "sum_of": tools_sum_of.sum_of,
    "quotient_of": tools_quotient_of.quotient_of,
    "calculate": tools_calculate.calculate,
}
_NO_VERBS = {"calculate"}


# This snapshot is where a tool's model-facing text is reviewed. `TOOL_SCHEMAS_UPDATE=1` rewrites it
# and fails.
_TOOL_SCHEMAS = Path(__file__).resolve().parent / "fixtures" / "tool_schemas.json"


async def test_registered_tool_definitions_match_the_snapshot() -> None:
    tools = await mcp.list_tools(run_middleware=False)
    registered = {
        tool.name: tool.to_mcp_tool().model_dump(mode="json", by_alias=True) for tool in tools
    }

    if os.environ.get("TOOL_SCHEMAS_UPDATE") == "1":
        written = json.dumps(registered, indent=2, sort_keys=True) + "\n"
        if written != _TOOL_SCHEMAS.read_text():
            _TOOL_SCHEMAS.write_text(written)
            pytest.fail(f"rewrote {_TOOL_SCHEMAS.name}; review its diff and run again")
    expected = json.loads(_TOOL_SCHEMAS.read_text())
    assert registered == expected


async def test_every_registered_tool_keeps_its_in_process_twins_schema_and_description() -> None:
    twins = FastMCP(name="in-process")
    in_process = dict(_IN_PROCESS_TWINS)
    for name, fn in in_process.items():
        twins.add_tool(declared_tool(Tool.from_function(fn, name=name)))
    async with Client(twins) as twin_client, Client(mcp) as client:
        expected = {tool.name: tool for tool in await twin_client.list_tools()}
        registered = {tool.name: tool for tool in await client.list_tools()}

    assert set(registered) == set(expected)
    leveled = set()
    rebuilding = set()
    for name, tool in registered.items():
        schema = copy.deepcopy(tool.input_schema)
        if name not in _NO_VERBS:
            assert schema["properties"].pop(FOLLOWS_TREE)["type"] == "boolean", name
        if schema["properties"].pop("place_level", None) is not None:
            leveled.add(name)
        if schema["properties"].pop("rebuild_lost_frames", None) is not None:
            rebuilding.add(name)
        assert schema == expected[name].input_schema, name
        assert tool.description == expected[name].description, name
    # One builds a runner filter step, and the other rebuilds a frame the runner lost.
    assert leveled == {"aggregate", "rank", "share_of"}
    assert rebuilding == set(in_process) - _NO_VERBS


@pytest.mark.parametrize(("verb_fn", "verb_name"), [(aggregate, "aggregate"), (compare, "compare")])
async def test_backstop_wrapper_leaves_the_registered_schema_and_description_unchanged(
    verb_fn, verb_name: str
) -> None:
    """Guards against a wrapper change that alters what fastmcp parses."""
    bare_server = FastMCP(name="bare")
    bare_server.tool(verb_fn)
    wrapped_server = FastMCP(name="wrapped")
    wrapped_server.tool(_with_internal_error_backstop(verb_fn, verb_name))

    async with Client(bare_server) as bare_client, Client(wrapped_server) as wrapped_client:
        (bare_tool,) = await bare_client.list_tools()
        (wrapped_tool,) = await wrapped_client.list_tools()

    assert bare_tool.name == wrapped_tool.name == verb_name
    assert wrapped_tool.description == bare_tool.description
    assert wrapped_tool.input_schema == bare_tool.input_schema


def _aggregate_args(handles):
    return {"frame_ref": handles.plain_single_unit, "aggregation": "sum"}


def _compare_args(handles):
    return {
        "frame_ref": handles.plain_single_unit,
        "left_entity": {"reporter": "dcid:USA"},
        "right_entity": {"reporter": "dcid:GBR"},
    }


def _growth_args(handles):
    return {"frame_ref": handles.time_series_with_gap, "window_start": "2017", "window_end": "2018"}


def _rank_args(handles):
    return {"frame_ref": handles.plain_single_unit, "rank_by": ["reporter"]}


def _share_of_args(handles):
    return {
        "frame_ref": handles.join_pair[0],
        "denominator_frame_ref": handles.join_pair[1],
        "numerator_entity": {"reporter": "dcid:USA"},
        "denominator_entity": {"reporter": "dcid:USA"},
    }


def _quotient_of_args(handles):
    return {
        "frame_ref": handles.plain_single_unit,
        "numerator_entity": {"reporter": "dcid:USA"},
        "denominator_entity": {"reporter": "dcid:GBR"},
    }


def _join_args(handles):
    return {"frame_ref": handles.join_pair[0], "right_frame_ref": handles.join_pair[1]}


def _filter_args(handles):
    return {"frame_ref": handles.plain_single_unit}


_KNOWN_TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
_SECRET_FAILURE = (
    "403 on gs://dfo-prod-frames/private/frame.parquet for "
    "serviceAccount:runtime@dfo-prod.iam.gserviceaccount.com"
)

_BACKSTOP_CASES = [
    ("aggregate", _aggregate_args),
    ("compare", _compare_args),
    ("growth", _growth_args),
    ("rank", _rank_args),
    ("share_of", _share_of_args),
    ("quotient_of", _quotient_of_args),
    ("join", _join_args),
    ("filter", _filter_args),
]


@pytest.mark.parametrize(
    ("tool_name", "args_builder"), _BACKSTOP_CASES, ids=[case[0] for case in _BACKSTOP_CASES]
)
async def test_registration_site_backstop_converts_an_unanticipated_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    handles: SeededFixtures,
    tool_name: str,
    args_builder,
) -> None:
    """The refusal has no trace id and none of the exception's text. The log line has both."""

    def _raise(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError(_SECRET_FAILURE)

    monkeypatch.setattr(verbs, "run_on_runner", _raise)
    monkeypatch.setattr(refusal_module, "current_trace_id", lambda: _KNOWN_TRACE_ID)

    with caplog.at_level(logging.ERROR, logger=server.__name__):
        async with Client(server.mcp) as client:
            result = await client.call_tool(tool_name, args_builder(handles), raise_on_error=False)

    assert result.is_error is True
    assert result.structured_content["code"] == "internal_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"
    assert result.structured_content["fix"] == {"tool": tool_name}
    replied = result.content[0].text + json.dumps(result.structured_content)
    assert _KNOWN_TRACE_ID not in replied
    assert "gs://" not in replied
    assert "iam.gserviceaccount.com" not in replied
    [record] = [r for r in caplog.records if r.name == server.__name__]
    assert _KNOWN_TRACE_ID in record.getMessage()
    assert record.exc_info is not None
    assert str(record.exc_info[1]) == _SECRET_FAILURE


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [("nonexistent_verb", {}), ("aggregate", {"not_a_parameter": 1})],
    ids=["unknown tool name", "unknown argument"],
)
async def test_backstop_leaves_protocol_failures_to_report_themselves(
    tool_name: str, args: dict[str, object]
) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool(tool_name, args, raise_on_error=False)

    assert result.is_error is True
    assert result.structured_content is None or (
        result.structured_content.get("code") != "internal_error"
    )


_VERBS = {
    "aggregate",
    "compare",
    "growth",
    "rank",
    "share_of",
    "join",
    "filter",
    "sum_of",
    "quotient_of",
}


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [("frobnicate", {}), ("get_data", {})],
    ids=["made-up name", "another server's tool name"],
)
async def test_unknown_tool_name_names_the_registered_verbs(
    tool_name: str, args: dict[str, object]
) -> None:
    async with Client(server.mcp) as client:
        result = await client.call_tool(tool_name, args, raise_on_error=False)

    assert result.is_error is True
    (content,) = result.content
    assert tool_name in content.text
    for verb in _VERBS:
        assert verb in content.text
    assert "tools/list" in content.text


async def test_healthz_custom_route() -> None:
    app = mcp.http_app(transport="http")
    transport = httpx2.ASGITransport(app=app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        response = await http_client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
