"""Tests for the `search` tool: translation, client wiring, and refusals."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Coroutine
from typing import Any

import httpx2
import pytest
from common.service.call_limit import CallDeadline, use_call_deadline
from data_mcp.search import tool as search_tool
from data_mcp.search.answer import render_answer
from data_mcp.search.digest import render_digest
from data_mcp.search.result import (
    SEARCH_CONTEXT_META_KEY,
    SEARCH_DOCUMENTS_META_KEY,
    SEARCH_ENVELOPE_META_KEY,
    SEARCH_REFUSED_META_KEY,
)
from data_mcp.search.tool import (
    TIME_FORMS,
    SearchContext,
    SearchEntity,
    SearchOperation,
    SearchPart,
    SearchSource,
    search,
    to_wire_request,
)
from data_mcp.server import mcp
from data_mcp.sources import tool as sources_tool
from data_mcp.sources.render import NOT_READABLE
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.client import CallToolResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import TypeAdapter, ValidationError
from testkit.clock import FakeClock

from ..conftest import (
    _reset_client,  # noqa: F401 (re-exported for test_search_tool_definition_store.py)
)
from ..sources.test_tool import _catalogue, _documentation
from ..upstream.test_client import _client, _problem_body, text_of
from .test_digest import _envelope, _spec

Handler = (
    Callable[[httpx2.Request], httpx2.Response]
    | Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]
)


async def _call_search(
    handler: Handler, parts: list[dict[str, object]], *, raw_query: str | None = None
) -> CallToolResult:
    arguments: dict[str, object] = {"parts": parts}
    if raw_query is not None:
        arguments["raw_query"] = raw_query
    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            return await client.call_tool("search", arguments, raise_on_error=False)


def _json_handler(status: int, payload: dict[str, Any]) -> Handler:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=payload)

    return handler


# to_wire_request translation


def test_to_wire_request_renames_fields_and_nests_correctly() -> None:
    parts = [
        SearchPart(
            variable="malaria grants",
            entities=[
                SearchEntity(text="France", role="from"),
                SearchEntity(text="Togo", role="to"),
            ],
            time="2015 to 2024",
            unit="US dollars",
            sources=[SearchSource(text="OECD"), SearchSource(text="CRS", exclude=True)],
        )
    ]

    wire = to_wire_request(parts, raw_query="malaria grants from France to Togo")

    assert wire == {
        "schema_version": 1,
        "input": {
            "kind": "parsed",
            "parts": [
                {
                    "variable_text": "malaria grants",
                    "entities": [
                        {"text": "France", "role_text": "from"},
                        {"text": "Togo", "role_text": "to"},
                    ],
                    "time_text": "2015 to 2024",
                    "unit_text": "US dollars",
                    "sources": [
                        {"text": "OECD", "polarity": "include"},
                        {"text": "CRS", "polarity": "exclude"},
                    ],
                }
            ],
            "raw_query": "malaria grants from France to Togo",
        },
        "response_options": {"include_skills": True},
    }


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


def test_to_wire_request_with_no_parts_sends_the_raw_text_door() -> None:
    wire = to_wire_request(None, raw_query="ODA to Kenya from all official donors")

    assert wire["input"] == {"kind": "raw_text", "query": "ODA to Kenya from all official donors"}


def test_to_wire_request_with_neither_parts_nor_query_raises() -> None:
    with pytest.raises(ValueError):
        to_wire_request(None, raw_query=None)


async def test_search_with_neither_parts_nor_query_refuses_request_invalid() -> None:
    result = await search()

    assert result.is_error
    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"


def test_to_wire_request_drops_none_fields() -> None:
    wire = to_wire_request([SearchPart(variable="malaria grants")], raw_query=None)

    assert wire["input"] == {"kind": "parsed", "parts": [{"variable_text": "malaria grants"}]}
    assert "raw_query" not in wire["input"]


# A carried entry as Search's `Entry` writes one, from an earlier part's sector choice.
CARRIED_SECTOR = {
    "axis": "sector",
    "option_id": "sector:120",
    "provenance": "carried",
    "concept": "health",
    "origin": {"kind": "choice", "choice_id": "spec_6176d83382fca6c596e00cb242a06803:sector"},
}


@pytest.mark.parametrize(
    ("context", "members"),
    [
        (
            SearchContext(user_message="now Ghana", carried_entries=[CARRIED_SECTOR]),
            {"user_message": "now Ghana", "carried_entries": [CARRIED_SECTOR]},
        ),
        (
            SearchContext(user_message="health aid to Africa"),
            {"user_message": "health aid to Africa"},
        ),
        (SearchContext(carried_entries=[CARRIED_SECTOR]), {"carried_entries": [CARRIED_SECTOR]}),
        (SearchContext(), {}),
        (None, {}),
    ],
)
def test_a_parsed_request_carries_the_context_members_that_are_set(
    context: SearchContext | None, members: dict[str, object]
) -> None:
    wire = to_wire_request([SearchPart(variable="aid")], raw_query=None, context=context)

    assert wire["input"] == {"kind": "parsed", "parts": [{"variable_text": "aid"}], **members}


def test_a_long_message_is_sent_as_its_newest_4000_characters() -> None:
    message = "q" * 3990 + "\n(then: now Ghana)"

    wire = to_wire_request(
        [SearchPart(variable="aid")], raw_query=None, context=SearchContext(user_message=message)
    )

    assert wire["input"]["user_message"] == message[-4000:]
    assert wire["input"]["user_message"].endswith("(then: now Ghana)")


def test_at_most_the_16_newest_carried_entries_are_sent() -> None:
    entries = [{**CARRIED_SECTOR, "concept": f"concept-{index}"} for index in range(20)]

    wire = to_wire_request(
        [SearchPart(variable="aid")],
        raw_query=None,
        context=SearchContext(carried_entries=entries),
    )

    assert wire["input"]["carried_entries"] == entries[4:]


def test_the_raw_text_door_takes_no_context() -> None:
    context = SearchContext(user_message="now Ghana", carried_entries=[CARRIED_SECTOR])

    wire = to_wire_request(None, raw_query="aid to Ghana", context=context)

    assert wire["input"] == {"kind": "raw_text", "query": "aid to Ghana"}


async def test_the_context_stays_off_the_tools_input_schema() -> None:
    async with Client(mcp) as client:
        tools = {tool.name: tool for tool in await client.list_tools()}

    assert set(tools["search"].input_schema["properties"]) == {"parts", "raw_query"}


async def _search_with_meta(meta: dict[str, object]) -> tuple[CallToolResult, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []
    envelope = _envelope("definite", spec=_spec())

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=envelope)

    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "search", {"parts": [{"variable": "aid"}]}, meta=meta, raise_on_error=False
            )
    return result, sent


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
    members = context if enabled else {}
    assert [body["input"] for body in sent] == [
        {"kind": "parsed", "parts": [{"variable_text": "aid"}], **members}
    ]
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
    assert [body["input"] for body in sent] == [
        {"kind": "parsed", "parts": [{"variable_text": "aid"}]}
    ]


def test_to_wire_request_carries_open_roles_as_given() -> None:
    parts = [
        SearchPart(
            variable="debt service",
            entities=[SearchEntity(text="Nigeria", role="debtor")],
            open_roles=["creditor"],
        )
    ]

    wire = to_wire_request(parts, raw_query=None)

    assert wire["input"]["parts"][0]["open_roles"] == ["creditor"]


@pytest.mark.parametrize(
    ("entities", "expected_entities"),
    [
        ([SearchEntity(text="Africa", members=True)], [{"text": "Africa", "members": True}]),
        ([SearchEntity(text="Kenya")], [{"text": "Kenya"}]),
    ],
)
def test_country_rankings_keep_the_scope_the_user_named(
    entities: list[SearchEntity], expected_entities: list[dict[str, object]]
) -> None:
    wire = to_wire_request(
        [
            SearchPart(
                variable="external debt",
                entities=entities,
                operations=[SearchOperation(verb="rank", phrase="top 5 countries", over="place")],
            )
        ],
        raw_query=None,
    )

    part = wire["input"]["parts"][0]
    assert part["entities"] == expected_entities
    assert "open_roles" not in part


@pytest.mark.parametrize(
    ("operations", "expected"),
    [
        (None, None),
        (
            [SearchOperation(verb="rank", phrase="top 5 creditors", over="origin")],
            [{"verb": "rank", "phrase": "top 5 creditors", "over": "origin"}],
        ),
        (
            [SearchOperation(verb="forecast", phrase="to 2050", target_year=2050)],
            [{"verb": "forecast", "phrase": "to 2050", "target_year": 2050}],
        ),
    ],
)
def test_to_wire_request_sends_operations_only_when_set(
    operations: list[SearchOperation] | None, expected: list[dict[str, object]] | None
) -> None:
    wire = to_wire_request([SearchPart(variable="x", operations=operations)], raw_query=None)

    assert wire["input"]["parts"][0].get("operations") == expected


@pytest.mark.parametrize(
    ("operation", "error_type"),
    [
        ({"verb": "rank", "phrase": "top 5", "order": "desc"}, "extra_forbidden"),
        ({"verb": "sort", "phrase": "top 5"}, "literal_error"),
        ({"verb": "rank", "phrase": "top 5", "over": "donor"}, "literal_error"),
        ({"verb": "rank", "phrase": "top\n5"}, "value_error"),
        ({"verb": "rank", "phrase": "   "}, "value_error"),
        ({"verb": "rank", "phrase": "top 5", "target_year": 2050}, "value_error"),
        ({"verb": "forecast", "phrase": "to 2300", "target_year": 2300}, "less_than_equal"),
    ],
)
def test_an_operation_the_door_would_refuse_is_refused_locally(
    operation: dict[str, object], error_type: str
) -> None:
    with pytest.raises(ValidationError) as refused:
        SearchOperation.model_validate(operation)

    assert [error["type"] for error in refused.value.errors()] == [error_type]


def test_an_empty_operations_list_is_refused() -> None:
    with pytest.raises(ValidationError) as refused:
        SearchPart.model_validate({"variable": "x", "operations": []})

    assert [error["type"] for error in refused.value.errors()] == ["too_short"]


def test_to_wire_request_entity_with_no_role_omits_role_text() -> None:
    parts = [SearchPart(variable="x", entities=[SearchEntity(text="Togo")])]

    wire = to_wire_request(parts, raw_query=None)

    assert wire["input"]["parts"][0]["entities"] == [{"text": "Togo"}]


@pytest.mark.parametrize(
    ("members", "expected"),
    [
        (None, {"text": "Africa"}),
        (False, {"text": "Africa"}),
        (True, {"text": "Africa", "members": True}),
    ],
)
def test_to_wire_request_sends_members_only_when_set(
    members: bool | None, expected: dict[str, object]
) -> None:
    parts = [SearchPart(variable="x", entities=[SearchEntity(text="Africa", members=members)])]

    wire = to_wire_request(parts, raw_query=None)

    assert wire["input"]["parts"][0]["entities"] == [expected]


@pytest.mark.parametrize(
    ("separate", "sent"),
    [(None, False), (False, False), (True, True)],
)
def test_to_wire_request_sends_separate_only_when_set(separate: bool | None, sent: bool) -> None:
    wire = to_wire_request([SearchPart(variable="health aid", separate=separate)], raw_query=None)

    part = wire["input"]["parts"][0]
    assert ("separate" in part) is sent
    assert part.get("separate", False) is sent


@pytest.mark.parametrize(
    ("identities", "expected"),
    [
        (
            [{"name": "Democratic Republic of the Congo"}, {"name": "Republic of the Congo"}],
            [
                {"text": "Congo", "role_text": "from", "name": "Democratic Republic of the Congo"},
                {"text": "Congo", "role_text": "to", "name": "Republic of the Congo"},
            ],
        ),
        (
            [{"dcid": "country/COD"}, {"dcid": "country/COG"}],
            [
                {"text": "Congo", "role_text": "from", "dcid": "country/COD"},
                {"text": "Congo", "role_text": "to", "dcid": "country/COG"},
            ],
        ),
    ],
    ids=["name", "dcid"],
)
def test_two_entities_written_alike_go_out_as_two_rows_with_their_identities(
    identities: list[dict[str, str]], expected: list[dict[str, str]]
) -> None:
    entities = [
        SearchEntity(text="Congo", role=role, **identity)
        for role, identity in zip(("from", "to"), identities, strict=True)
    ]

    wire = to_wire_request([SearchPart(variable="aid", entities=entities)], raw_query=None)

    assert wire["input"]["parts"][0]["entities"] == expected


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


def test_to_wire_request_asks_for_skills_and_leaves_include_observations_unset() -> None:
    wire = to_wire_request([SearchPart(variable="x")], raw_query=None)

    assert wire["response_options"] == {"include_skills": True}


# The docstring's worked example


def test_docstring_worked_example_validates_against_search_part() -> None:
    assert search.__doc__ is not None
    match = re.search(r"```json\n(.*?)\n```", search.__doc__, re.DOTALL)
    assert match is not None

    payload = json.loads(match.group(1))
    parts = TypeAdapter(list[SearchPart]).validate_python(payload["parts"])

    assert len(parts) == 2
    assert parts[0].entities is not None
    assert parts[0].entities[0].role == "to"


def test_docstring_ranking_example_opens_the_creditor_side_and_ranks_it() -> None:
    assert search.__doc__ is not None
    match = re.search(
        r"\"Who are Kenya's top 5 creditors\?\" is `(\{.*?\})`", search.__doc__, re.DOTALL
    )
    assert match is not None

    part = SearchPart.model_validate(json.loads(match.group(1)))
    wire = to_wire_request([part], raw_query="Who are Kenya's top 5 creditors?")

    (wire_part,) = wire["input"]["parts"]
    assert wire_part["open_roles"] == ["creditor"]
    assert [operation["verb"] for operation in wire_part["operations"]] == ["rank"]


def test_recipient_ranking_uses_destination_without_a_role_placeholder() -> None:
    wire = to_wire_request(
        [
            SearchPart(
                variable="ODA",
                operations=[
                    SearchOperation(
                        verb="rank",
                        phrase="top 5 recipients",
                        over="destination",
                    )
                ],
            )
        ],
        raw_query="What are the top 5 ODA recipients in the latest year?",
    )

    (wire_part,) = wire["input"]["parts"]
    assert "entities" not in wire_part
    assert "open_roles" not in wire_part
    assert wire_part["operations"] == [
        {"verb": "rank", "phrase": "top 5 recipients", "over": "destination"}
    ]


# End-to-end tool wiring of the result's three parts and is_error


@pytest.mark.parametrize(
    ("status", "payload"),
    [
        ("definite", {"spec": _spec()}),
        (
            "candidates",
            {
                "candidates": {
                    "ordering": "intent_rank",
                    "max_candidates": 5,
                    "specs": [_spec(spec_id="a"), _spec(spec_id="b")],
                    "truncated": False,
                }
            },
        ),
        ("no_data", {"no_data": {"reason": "no_observations", "category": "absent"}}),
        (
            "unsupported",
            {
                "unsupported": {
                    "code": "facet_binding_unsupported",
                    "pointer": "/identity/facets/provenance",
                    "detail": "no binding exists",
                    "definition": {},
                }
            },
        ),
    ],
)
async def test_every_semantic_status_is_a_success_of_digest_answer_and_envelope(
    status: str, payload: dict[str, Any]
) -> None:
    envelope = _envelope(status, **payload)
    handler = _json_handler(200, envelope)

    result = await _call_search(handler, [{"variable": "malaria grants"}])

    assert result.is_error is False
    assert text_of(result) == render_digest(envelope)
    assert result.structured_content == render_answer(envelope)
    assert result.meta is not None
    assert result.meta[SEARCH_ENVELOPE_META_KEY] == envelope
    assert "diagnostics" not in (result.structured_content or {})


async def test_a_search_with_no_parts_reads_the_query_on_the_raw_text_door() -> None:
    sent: list[dict[str, Any]] = []
    envelope = _envelope("definite", spec=_spec())
    defaulted = {
        "code": "role_scope_defaulted",
        "severity": "warn",
        "message": "no provider was named; the answer was resolved across every provider with data.",
    }
    envelope["parts"][0]["warnings"] = [defaulted]

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=envelope)

    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            result = await client.call_tool(
                "search", {"raw_query": "ODA to Kenya in 2024"}, raise_on_error=False
            )

    assert [body["input"] for body in sent] == [
        {"kind": "raw_text", "query": "ODA to Kenya in 2024"}
    ]
    assert result.is_error is False
    assert result.meta is not None
    assert result.meta[SEARCH_ENVELOPE_META_KEY] == envelope
    assert "role_scope_defaulted" in json.dumps(result.structured_content)


async def test_a_refusal_carries_its_teaching_payload_and_no_envelope() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    result = await _call_search(handler, [{"variable": "malaria grants"}])

    assert result.is_error is True
    assert result.structured_content is not None
    assert "retry_mode" in result.structured_content
    assert not result.meta or SEARCH_ENVELOPE_META_KEY not in result.meta


async def test_skills_the_envelope_attaches_reach_the_digest() -> None:
    spec = _spec()
    spec["resolved"]["skills"] = ["health-financing"]
    envelope = _envelope("definite", spec=spec)
    envelope["skills"] = {
        "health-financing": {
            "id": "health-financing",
            "name": "health-financing",
            "description": "Health aid purpose codes and deflation choices.",
            "content_version": "sha256:abc",
        }
    }
    sent: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json=envelope)

    result = await _call_search(handler, [{"variable": "health aid"}])

    assert sent[0]["response_options"]["include_skills"] is True
    assert result.is_error is False
    assert "- health-financing: Health aid purpose codes and deflation choices." in text_of(result)


async def test_a_no_data_part_counts_the_stat_vars_it_checked_naming_none() -> None:
    """`elected_count` counts the flagged match's family. For "top donors to guatemala
    since 2020" Search checked 6,310 StatVars, which the digest counts without naming
    one."""
    envelope = _envelope(
        "no_data",
        no_data={
            "reason": "qualifier_not_bound",
            "category": "absent",
            "elected_count": 6_310,
            "flagged_match": _spec(spec_id="spec_flagged", member_count=6_310),
        },
    )

    result = await _call_search(_json_handler(200, envelope), [{"variable": "top donors"}])

    assert result.is_error is False
    assert result.meta is not None
    assert result.meta[SEARCH_ENVELOPE_META_KEY] == envelope
    assert "Checked 6,310 StatVars." in text_of(result)


# Refusal paths


async def test_transport_error_becomes_a_refusal() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("boom", request=request)

    result = await _call_search(handler, [{"variable": "malaria grants"}])

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["retry_mode"] == "retry_after_delay"


@pytest.mark.parametrize(
    ("attempt_cost_s", "attempts"),
    [(0.0, 2), (3.0, 1)],
    ids=["a fast 503 is retried", "a 503 that spent the budget is not"],
)
async def test_a_retry_starts_only_while_the_call_budget_has_time_left(
    monkeypatch: pytest.MonkeyPatch, attempt_cost_s: float, attempts: int
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(
        search_tool,
        "_call_deadline",
        lambda _budget_s: CallDeadline.after(2.5, clock=clock),
    )
    envelope = _envelope("no_data", no_data={"reason": "no_observations", "category": "absent"})
    calls = 0

    def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        clock.now += attempt_cost_s
        if calls == 1:
            return httpx2.Response(
                503, content=_problem_body(code="temporarily_unavailable", retryable=True)
            )
        return httpx2.Response(200, json=envelope)

    result = await _call_search(handler, [{"variable": "malaria grants"}])

    assert calls == attempts
    assert result.is_error is (attempts == 1)


async def test_the_resolve_gets_the_whole_search_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resolve keeps the full deadline: nothing is held back for the
    documentation reads, which run only if enough time is left after it."""
    clock = FakeClock()
    deadline = CallDeadline.after(30.0, clock=clock)
    monkeypatch.setattr(search_tool, "_call_deadline", lambda _budget_s: deadline)
    seen: list[CallDeadline | None] = []

    async def resolve(
        _wire: object, *, deadline: CallDeadline | None = None, **_kwargs: object
    ) -> dict[str, Any]:
        seen.append(deadline)
        return _envelope("no_data", no_data={"reason": "no_observations", "category": "absent"})

    monkeypatch.setattr(search_tool, "resolve_and_register", resolve)

    await _call_search(_json_handler(200, {}), [{"variable": "malaria grants"}])

    assert [d.remaining() for d in seen if d is not None] == [30.0]


async def test_a_catalogue_answer_with_too_little_time_left_reads_nothing_and_names_its_sources_unread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(
        search_tool,
        "_call_deadline",
        lambda _budget_s: CallDeadline.after(
            search_tool.MIN_DOCUMENTATION_TIME_S - 1.0, clock=clock
        ),
    )
    requested: list[str] = []
    handler = _graph_serving(
        _catalogue_answer(_CENSUS, _WORLD_BANK),
        documentation=httpx2.Response(200, json=_documentation()),
        requested=requested,
    )

    result = await _call_search(handler, [{"variable": "what about the Kenya Census data"}])

    assert result.is_error is False
    assert requested == ["/api/search/resolve"]
    assert SEARCH_DOCUMENTS_META_KEY not in (result.meta or {})
    text = text_of(result)
    assert "the documentation of Kenya Census" in text
    assert "DFO holds Kenya Census" not in text


async def test_a_catalogue_answer_with_too_little_time_left_still_marks_a_kindless_source_not_readable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = FakeClock()
    monkeypatch.setattr(
        search_tool,
        "_call_deadline",
        lambda _budget_s: CallDeadline.after(
            search_tool.MIN_DOCUMENTATION_TIME_S - 1.0, clock=clock
        ),
    )
    kindless = {"ref": "dc/d/Odd", "label": "Odd"}
    handler = _graph_serving(
        _catalogue_answer(_CENSUS, kindless),
        documentation=httpx2.Response(200, json=_documentation()),
        requested=[],
    )

    result = await _call_search(handler, [{"variable": "what about the Odd data"}])

    assert (result.meta or {})[SEARCH_REFUSED_META_KEY] == {kindless["ref"]: NOT_READABLE}
    text = text_of(result)
    assert "Not read, not a source the documentation read accepts" in text
    assert "the documentation of Kenya Census" in text


async def test_request_invalid_problem_body_becomes_a_correct_and_retry_refusal_with_pointer() -> (
    None
):
    problem = json.loads(
        _problem_body(
            code="request_invalid", retryable=False, pointer="/input/parts/0/variable_text"
        )
    )
    handler = _json_handler(400, problem)

    result = await _call_search(handler, [{"variable": "malaria grants"}])

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert result.structured_content["retry_mode"] == "correct_and_retry"
    assert result.structured_content["fix"]["tool"] == "search"
    assert result.structured_content["fix"]["problems"][0].startswith("parts.0.variable_text: ")


# Unusable search responses form the same class of gap `get_data_tool.py` guards its
# own mint response against, applied here to the resolve response.


async def test_non_json_search_response_refuses_rather_than_raising() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b"not json")

    result = await _call_search(handler, [{"variable": "malaria grants"}])

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"


async def test_invalid_utf8_search_response_refuses_rather_than_raising() -> None:
    """`httpx2.Response.json()` raises `UnicodeDecodeError` on invalid UTF-8, a `ValueError`
    sibling of `json.JSONDecodeError` rather than a subclass, so a bare `except
    json.JSONDecodeError` lets this escape uncaught.
    """

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=b"\xff\xfe\x00invalid utf8 \xff")

    result = await _call_search(handler, [{"variable": "malaria grants"}])

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"


async def test_malformed_envelope_refuses_rather_than_raising() -> None:
    """A warning entry that isn't a mapping breaks `_warning_lines`' `.get()` walk in
    `render_digest`. No spec node here gives `_register_definitions` anything to trip
    over first, so this proves the render-side guard specifically.
    """
    envelope = {
        "status": "definite",
        "parts": [{"status": "definite", "variable_text": "x", "spec": _spec()}],
        "diagnostics": {"warnings": ["oops"]},
    }
    handler = _json_handler(200, envelope)

    result = await _call_search(handler, [{"variable": "malaria grants"}])

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"


async def test_malformed_spec_node_in_register_definitions_refuses_rather_than_raising() -> None:
    """A non-mapping `spec` on a definite part breaks `_register_definitions`'s own `.get()`
    walk in `_spec_nodes`, which runs before `render_digest`, so a guard placed only around
    rendering can't catch this. The exception has to be caught around `_register_definitions`
    itself, not just around the render call that happens to run after it.
    """
    envelope = {
        "status": "definite",
        "parts": [{"status": "definite", "variable_text": "x", "spec": "not-a-spec"}],
    }
    handler = _json_handler(200, envelope)

    result = await _call_search(handler, [{"variable": "malaria grants"}])

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "upstream_error"
    assert result.structured_content["retry_mode"] == "do_not_retry"


# Local argument validation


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


async def test_raw_query_over_max_chars_is_rejected_locally() -> None:
    arguments = {"parts": [{"variable": "malaria grants"}], "raw_query": "x" * 2001}

    async with Client(mcp) as client:
        result = await client.call_tool("search", arguments, raise_on_error=False)

    assert result.is_error is True


async def test_empty_raw_query_is_rejected_locally() -> None:
    arguments = {"parts": [{"variable": "malaria grants"}], "raw_query": ""}

    async with Client(mcp) as client:
        result = await client.call_tool("search", arguments, raise_on_error=False)

    assert result.is_error is True


async def test_a_catalogue_answer_returns_searchs_reading_with_no_parts_and_no_definitions() -> (
    None
):
    """A `catalogue` answer (the question asked what DFO holds) carries a scope and no
    parts. The tool returns that reading as its result and registers nothing, since
    nothing in it carries a spec_id."""
    body = {
        "schema_version": 1,
        "kind": "catalogue",
        "query_echo": {"entry_path": "parsed", "extract_skipped": False},
        "diagnostics": {"engine_build": "test", "trace_id": "trace-1", "warnings": []},
        "scope": {"place": {"ref": "country/KEN", "label": "Kenya"}},
    }

    result = await _call_search(_json_handler(200, body), [{"variable": "what data do you have"}])

    assert result.is_error is False
    assert text_of(result).startswith("Search read this question as asking what data DFO holds")
    assert "It named Kenya." in text_of(result)
    assert result.structured_content == {
        "kind": "catalogue",
        "status": None,
        "parts": [],
        "scope": {"place": {"ref": "country/KEN", "label": "Kenya"}},
    }


_CENSUS = {"ref": "dc/d/OpenDataForAfrica_KenyaCensus", "label": "Kenya Census", "kind": "dataset"}
_WORLD_BANK = {"ref": "dc/s/WorldBank", "label": "World Bank", "kind": "source"}
_CENSUS_DOC_PATH = "/api/graph/documentation/dc/d/OpenDataForAfrica_KenyaCensus"


def _catalogue_answer(*sources: dict[str, str]) -> dict[str, Any]:
    """A catalogue answer whose scope names `sources`, as the resolve route serves it."""
    return {
        "schema_version": 1,
        "kind": "catalogue",
        "query_echo": {"entry_path": "raw_text", "extract_skipped": False},
        "diagnostics": {"engine_build": "test", "trace_id": "trace-1", "warnings": []},
        "scope": {"sources": list(sources)},
    }


def _graph_serving(
    answer: dict[str, Any], *, documentation: httpx2.Response, requested: list[str]
) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        requested.append(request.url.path)
        if request.url.path.startswith("/api/graph/documentation/"):
            return documentation
        if request.url.path == "/api/graph/sources":
            return httpx2.Response(200, json=_catalogue())
        return httpx2.Response(200, json=answer)

    return handler


async def test_a_catalogue_answer_carries_a_named_datasets_documentation_and_a_publishers_datasets() -> (
    None
):
    """A named dataset's documentation, as `sources` renders it for that ref, and a
    named publisher's datasets from one catalogue read reach the digest and `_meta`."""
    requested: list[str] = []
    handler = _graph_serving(
        _catalogue_answer(_CENSUS, _WORLD_BANK),
        documentation=httpx2.Response(200, json=_documentation()),
        requested=requested,
    )

    result = await _call_search(handler, [{"variable": "what about the Kenya Census data"}])

    assert result.is_error is False
    assert sorted(requested) == sorted(
        ["/api/search/resolve", _CENSUS_DOC_PATH, "/api/graph/sources"]
    )
    documents = result.meta[SEARCH_DOCUMENTS_META_KEY]
    assert list(documents) == [_CENSUS["ref"], _WORLD_BANK["ref"]]
    assert documents[_CENSUS["ref"]].startswith(
        "# OECD Creditor Reporting System (CRS) [dc/d/OpenDataForAfrica_KenyaCensus]"
    )
    assert documents[_WORLD_BANK["ref"]].startswith(
        "# Datasets DFO holds from World Bank [dc/s/WorldBank]"
    )
    assert (
        "- World Development Indicators [dc/base/WorldDevelopmentIndicators]"
        in (documents[_WORLD_BANK["ref"]])
    )
    assert all(document in text_of(result) for document in documents.values())
    assert "Could not be read" not in text_of(result)


@pytest.mark.parametrize(
    ("documentation", "code", "stated"),
    [
        (
            httpx2.Response(500, content=_problem_body(code="internal_error", retryable=False)),
            "upstream_error",
            "Could not be read (upstream_error), so whether DFO holds it is unknown: the "
            "documentation of Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus].",
        ),
        (
            httpx2.Response(404, content=_problem_body(code="node_not_held", retryable=False)),
            "node_not_held",
            "Could not be read (node_not_held), so whether DFO holds it is unknown: the "
            "documentation of Kenya Census [dc/d/OpenDataForAfrica_KenyaCensus].",
        ),
    ],
    ids=["server-error", "not-held"],
)
async def test_a_failed_documentation_read_leaves_the_search_whole_and_states_why(
    documentation: httpx2.Response, code: str, stated: str, caplog: pytest.LogCaptureFixture
) -> None:
    requested: list[str] = []
    handler = _graph_serving(
        _catalogue_answer(_CENSUS), documentation=documentation, requested=requested
    )

    result = await _call_search(handler, [{"variable": "what about the Kenya Census data"}])

    assert result.is_error is False
    assert _CENSUS_DOC_PATH in requested
    assert SEARCH_DOCUMENTS_META_KEY not in (result.meta or {})
    text = text_of(result)
    assert stated in text
    assert result.meta[SEARCH_REFUSED_META_KEY] == {_CENSUS["ref"]: code}
    assert "just now" not in text
    assert "DFO holds Kenya Census" not in text
    assert "holds no" not in text
    [record] = [r for r in caplog.records if "named source read" in r.getMessage()]
    assert "TextContent" not in record.getMessage()
    assert f"refused: code={code} message=" in record.getMessage()


async def test_a_documentation_read_that_raises_leaves_the_search_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise TypeError("rendering failed")

    monkeypatch.setattr(sources_tool, "_documentation_summary", broken)
    handler = _graph_serving(
        _catalogue_answer(_CENSUS),
        documentation=httpx2.Response(200, json=_documentation()),
        requested=[],
    )

    result = await _call_search(handler, [{"variable": "what about the Kenya Census data"}])

    assert result.is_error is False
    assert (
        "Could not be read just now, so whether DFO holds it is unknown: the "
        "documentation of Kenya Census" in text_of(result)
    )


async def test_documentation_reads_stop_at_the_search_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resolve spends the whole search budget, so no documentation read starts and
    the digest names the dataset as unread."""
    clock = FakeClock()
    monkeypatch.setattr(
        search_tool,
        "_call_deadline",
        lambda _budget_s: CallDeadline.after(
            2.5 + search_tool.MIN_DOCUMENTATION_TIME_S, clock=clock
        ),
    )
    requested: list[str] = []
    answer = _catalogue_answer(_CENSUS)

    def handler(request: httpx2.Request) -> httpx2.Response:
        requested.append(request.url.path)
        clock.now += 3.0 + search_tool.MIN_DOCUMENTATION_TIME_S
        if request.url.path.startswith("/api/graph/documentation/"):
            return httpx2.Response(200, json=_documentation())
        return httpx2.Response(200, json=answer)

    result = await _call_search(handler, [{"variable": "what about the Kenya Census data"}])

    assert result.is_error is False
    assert requested == ["/api/search/resolve"]
    assert (
        "Could not be read just now, so whether DFO holds it is unknown: the "
        "documentation of Kenya Census" in text_of(result)
    )


async def test_documentation_reads_stop_at_the_combined_servers_call_deadline() -> None:
    """The combined server's call deadline ends before search's own budget, so it
    bounds the reads: none starts once it has passed."""
    clock = FakeClock()
    requested: list[str] = []
    answer = _catalogue_answer(_CENSUS)

    def handler(request: httpx2.Request) -> httpx2.Response:
        requested.append(request.url.path)
        clock.now += 3.0 + search_tool.MIN_DOCUMENTATION_TIME_S
        if request.url.path.startswith("/api/graph/documentation/"):
            return httpx2.Response(200, json=_documentation())
        return httpx2.Response(200, json=answer)

    with use_call_deadline(
        CallDeadline.after(2.5 + search_tool.MIN_DOCUMENTATION_TIME_S, clock=clock)
    ):
        result = await _call_search(handler, [{"variable": "what about the Kenya Census data"}])

    assert result.is_error is False
    assert requested == ["/api/search/resolve"]
    assert "DFO holds Kenya Census" not in text_of(result)


async def test_a_named_source_without_a_kind_is_logged_and_not_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`kind` is on every scope source the resolve contract sends; one without it is
    a contract violation and is not read."""
    requested: list[str] = []
    handler = _graph_serving(
        _catalogue_answer({"ref": _CENSUS["ref"], "label": _CENSUS["label"]}),
        documentation=httpx2.Response(200, json=_documentation()),
        requested=requested,
    )

    result = await _call_search(handler, [{"variable": "what about the Kenya Census data"}])

    assert requested == ["/api/search/resolve"]
    assert result.meta[SEARCH_REFUSED_META_KEY] == {_CENSUS["ref"]: NOT_READABLE}
    assert "just now" not in text_of(result)
    assert "DFO holds Kenya Census" not in text_of(result)
    assert any("has kind None" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("exclude", [False, True])
async def test_search_retries_an_ambiguous_source_with_the_chosen_reference(exclude):
    """The user's choice pins the offered identity while retaining the original wording."""
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx2.Response(200, json=_envelope("no_data", no_data={"reason": "no_match"}))

    result = await _call_search(
        handler,
        [
            {
                "variable": "debt service",
                "sources": [
                    {
                        "text": "World Bank",
                        "ref": "provenance/WorldBankInternationalDebtStatistics",
                        "exclude": exclude,
                    }
                ],
            }
        ],
    )

    assert not result.is_error
    assert seen[0]["input"]["parts"][0]["sources"] == [
        {
            "text": "World Bank",
            "ref": "provenance/WorldBankInternationalDebtStatistics",
            "polarity": "exclude" if exclude else "include",
        }
    ]


def test_to_wire_request_carries_source_code_verbatim() -> None:
    parts = [SearchPart(variable="debt service", source_code="DT.TDS.DEGG.CD")]

    wire = to_wire_request(parts, raw_query=None)

    assert wire["input"]["parts"][0]["source_code"] == "DT.TDS.DEGG.CD"
