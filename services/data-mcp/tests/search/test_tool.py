"""Tests for the `search` tool's arguments: their schema, local refusals, and the
conversation context a call sends, over dfo-apis' `/v2` answer route."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx2
import pytest
from common.mcp.meta_keys import SEARCH_CONTEXT_META_KEY
from data_mcp.search.answer_route import to_answer_request
from data_mcp.search.tool import TIME_FORMS, SearchEntity, SearchPart, search
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import TypeAdapter, ValidationError

from ..support.upstream_client import _client, text_of

CARRIED_SECTOR = {
    "axis": "sector",
    "option_id": "sector:120",
    "provenance": "carried",
    "concept": "health",
    "origin": {"kind": "choice", "choice_id": "spec_6176d83382fca6c596e00cb242a06803:sector"},
}

# A one-part answer of route 4, as dfo-apis serves it.
_ANSWER = {
    "release": "8a40550636415936e5f8fa142a210a3c56c2eec6893ecb5cc96e60614b1fe43b",
    "question": "aid",
    "status": "definite",
    "as_of": "2026-12-15",
    "parts": [
        {
            "index": 0,
            "status": "definite",
            "question": "aid",
            "dataset": {"id": "spec_" + "1" * 32, "href": "/v2/datasets/spec_" + "1" * 32},
            "sentence": "Aid.",
        }
    ],
}


async def _search_with_meta(meta: dict[str, object]) -> tuple[CallToolResult, list[dict[str, Any]]]:
    """`search` for "aid" with `meta`, and each body route 4 was posted."""
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v2/search/resolve":
            sent.append(json.loads(request.content))
            return httpx2.Response(200, json=_ANSWER)
        return httpx2.Response(200, json={"skills": []})

    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "search", {"parts": [{"variable": "aid"}]}, meta=meta, raise_on_error=False
            )
    return result, sent


def test_the_time_description_lists_exactly_the_forms_the_door_binds() -> None:
    description = SearchPart.model_json_schema()["properties"]["time"]["description"]

    assert TIME_FORMS == (
        "YYYY",
        "YYYY to YYYY",
        "since YYYY",
        "between YYYY and the latest",
        "latest",
    )
    assert all(f"'{form}'" in description for form in TIME_FORMS)


async def test_the_context_stays_off_the_tools_input_schema() -> None:
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}

    assert set(tools["search"].input_schema["properties"]) == {"parts"}


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"parts": []},
        {"raw_query": "ODA to Kenya in 2024"},
        {"parts": [{"variable": "ODA"}], "raw_query": "ODA to Kenya in 2024"},
    ],
    ids=["nothing", "empty_parts", "raw_query_only", "raw_query_beside_parts"],
)
async def test_a_search_without_parts_or_with_raw_query_is_refused_before_any_upstream_call(
    arguments: dict[str, object],
) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(500)

    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            result = await client.call_tool("search", arguments, raise_on_error=False)

    assert result.is_error is True
    assert requests == []
    named = "raw_query" if "raw_query" in arguments else "parts"
    assert named in text_of(result)


@pytest.mark.parametrize(
    ("setting", "enabled"),
    [(None, True), ("true", True), ("false", False)],
    ids=["unset", "on", "off"],
)
async def test_the_context_in_meta_reaches_search_unless_the_setting_is_off(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    exported_spans: InMemorySpanExporter,
    setting: str | None,
    enabled: bool,
) -> None:
    """Unset, the setting posts the context. Off, it drops the context, logs that at
    debug and marks it on the call's span."""
    if setting is None:
        monkeypatch.delenv("SEARCH_SENDS_CONVERSATION_CONTEXT", raising=False)
    else:
        monkeypatch.setenv("SEARCH_SENDS_CONVERSATION_CONTEXT", setting)
    context = {"user_message": "now Ghana", "carried_entries": [CARRIED_SECTOR]}

    with caplog.at_level(logging.DEBUG, logger="data_mcp.search.tool"):
        result, sent = await _search_with_meta({SEARCH_CONTEXT_META_KEY: context})

    assert result.is_error is False
    members = {"context": context} if enabled else {}
    assert sent == [{"parts": [{"text": "aid"}], **members}]
    dropped = [
        span
        for span in exported_spans.get_finished_spans()
        if (span.attributes or {}).get("dfo.search.context_dropped")
    ]
    assert len(dropped) == (0 if enabled else 1)
    assert any("context dropped" in r.getMessage() for r in caplog.records) is not enabled


_MALFORMED_ENTRIES = {
    "unknown-axis": {**CARRIED_SECTOR, "axis": "donor_type"},
    "undeclared-field": {**CARRIED_SECTOR, "weight": 2},
    "option-of-no-axis": {**CARRIED_SECTOR, "option_id": "120"},
    "no-origin": {key: value for key, value in CARRIED_SECTOR.items() if key != "origin"},
    "not-an-entry": "sector:120",
}


@pytest.mark.parametrize(
    "context",
    [
        pytest.param({"message": "now Ghana"}, id="undeclared-member"),
        *(
            pytest.param({"carried_entries": [CARRIED_SECTOR, entry]}, id=name)
            for name, entry in _MALFORMED_ENTRIES.items()
        ),
    ],
)
async def test_a_context_of_the_wrong_shape_is_refused_before_search_is_called(
    monkeypatch: pytest.MonkeyPatch, context: dict[str, object]
) -> None:
    monkeypatch.delenv("SEARCH_SENDS_CONVERSATION_CONTEXT", raising=False)

    result, sent = await _search_with_meta({SEARCH_CONTEXT_META_KEY: context})

    assert result.is_error
    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert sent == []


async def test_a_context_of_the_wrong_shape_is_dropped_unread_when_the_setting_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the setting off no context reaches Search, so its shape refuses nothing."""
    monkeypatch.setenv("SEARCH_SENDS_CONVERSATION_CONTEXT", "false")

    result, sent = await _search_with_meta({SEARCH_CONTEXT_META_KEY: {"message": "now Ghana"}})

    assert result.is_error is False
    assert sent == [{"parts": [{"text": "aid"}]}]


def test_a_part_carrying_operations_is_refused() -> None:
    with pytest.raises(ValidationError) as refused:
        SearchPart.model_validate(
            {"variable": "x", "operations": [{"verb": "rank", "phrase": "top 5"}]}
        )

    assert [(error["type"], error["loc"]) for error in refused.value.errors()] == [
        ("extra_forbidden", ("operations",))
    ]


def test_an_entity_with_both_a_name_and_a_dcid_is_refused() -> None:
    with pytest.raises(ValidationError) as refused:
        SearchEntity.model_validate(
            {"text": "Congo", "name": "Republic of the Congo", "dcid": "country/COG"}
        )

    assert [error["type"] for error in refused.value.errors()] == ["value_error"]


def test_an_entity_with_an_unknown_field_is_refused() -> None:
    with pytest.raises(ValidationError) as refused:
        SearchEntity.model_validate({"text": "Africa", "each_member": True})

    assert [error["type"] for error in refused.value.errors()] == ["extra_forbidden"]


def test_docstring_worked_example_validates_against_search_part() -> None:
    assert search.__doc__ is not None
    match = re.search(r"```json\n(.*?)\n```", search.__doc__, re.DOTALL)
    assert match is not None

    payload = json.loads(match.group(1))
    parts = TypeAdapter(list[SearchPart]).validate_python(payload["parts"])

    assert len(parts) == 2
    assert parts[0].entities is not None
    assert parts[0].entities[0].role == "to"


def test_docstring_ranking_example_opens_the_creditor_side() -> None:
    assert search.__doc__ is not None
    match = re.search(
        r"\"Who are Kenya's top 5 creditors\?\" is `(\{.*?\})`", search.__doc__, re.DOTALL
    )
    assert match is not None

    part = SearchPart.model_validate(json.loads(match.group(1)))
    body = to_answer_request([part])

    (wire_part,) = body["parts"]
    # Route 4 names the creditor's side of a flow `provider`.
    assert wire_part["open_roles"] == ["provider"]
    assert "operations" not in wire_part


async def test_empty_variable_is_rejected_locally() -> None:
    async with Client(mcp) as client:
        result = await client.call_tool(
            "search", {"parts": [{"variable": ""}]}, raise_on_error=False
        )

    assert result.is_error is True


async def test_seven_parts_is_rejected_locally() -> None:
    parts = [{"variable": f"variable {i}"} for i in range(7)]

    async with Client(mcp) as client:
        result = await client.call_tool("search", {"parts": parts}, raise_on_error=False)

    assert result.is_error is True
