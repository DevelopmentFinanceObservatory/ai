"""Tests for `resolve_definition`: one identity resolved again through Search's `dataset_resubmit` door."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from data_mcp.definitions.holder import set_store
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import DefinitionStore
from data_mcp.definitions.resolve_tool import RESUBMIT_READ_TIMEOUT_S
from data_mcp.search.result import SEARCH_ENVELOPE_META_KEY
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.client import CallToolResult

from ..support.upstream_client import Handler, _client, _problem_body

# The dev Search API's answer for "population of Guatemala": one definite part.
_RECORDED = json.loads(
    (
        Path(__file__).parent.parent
        / "fixtures"
        / "definitions"
        / "resolve_population_guatemala.json"
    ).read_text()
)
_SPEC = _RECORDED["parts"][0]["spec"]


def _arguments(**overrides: Any) -> dict[str, Any]:
    return {
        "spec_id": _SPEC["spec_id"],
        "identity": _SPEC["definition"]["identity"],
        **overrides,
    }


def _recorded_answer(
    posted: list[dict[str, Any]],
    envelope: dict[str, Any] = _RECORDED,
    *,
    read_timeouts: list[float] | None = None,
) -> Handler:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/api/search/resolve"
        posted.append(json.loads(request.content))
        if read_timeouts is not None:
            read_timeouts.append(request.extensions["timeout"]["read"])
        return httpx2.Response(200, json=envelope)

    return handler


async def _call(
    handler: Handler, arguments: dict[str, Any], store: DefinitionStore
) -> CallToolResult:
    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            # The lifespan sets a store of its own on entry; the tool reads it at call time.
            set_store(store)
            return await client.call_tool("resolve_definition", arguments, raise_on_error=False)


async def test_an_identity_is_posted_alone_and_search_s_answer_is_returned_and_stored() -> None:
    posted: list[dict[str, Any]] = []
    read_timeouts: list[float] = []
    store = InMemoryDefinitionStore()

    result = await _call(_recorded_answer(posted, read_timeouts=read_timeouts), _arguments(), store)

    assert result.is_error is False
    assert result.structured_content == {"spec_id": _SPEC["spec_id"], "status": "definite"}
    assert result.meta is not None
    assert result.meta[SEARCH_ENVELOPE_META_KEY] == _RECORDED
    (body,) = posted
    assert body == {
        "schema_version": 1,
        "input": {
            "kind": "dataset_resubmit",
            "entries": [
                {
                    "entry_kind": "identity",
                    "variable_text": _SPEC["spec_id"],
                    "identity": _SPEC["definition"]["identity"],
                }
            ],
        },
    }
    # A resubmit's member walk may read a family's whole subject set, which apis
    # bounds at 90 s, past the read timeout a search waits.
    assert read_timeouts == [pytest.approx(RESUBMIT_READ_TIMEOUT_S, abs=0.01)]
    held = await store.get(_SPEC["spec_id"], schema_version=1)
    assert held is not None
    assert json.loads(held.canonical_bytes) == _SPEC["definition"]["identity"]


async def test_an_identity_that_does_not_hash_to_its_spec_id_is_refused_before_search() -> None:
    posted: list[dict[str, Any]] = []
    identity = {**_SPEC["definition"]["identity"], "forged": True}
    store = InMemoryDefinitionStore()

    result = await _call(_recorded_answer(posted), _arguments(identity=identity), store)

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert posted == []
    assert await store.get(_SPEC["spec_id"], schema_version=1) is None


async def test_a_refusal_from_search_passes_through_and_stores_nothing() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(422, content=_problem_body(code="invalid_role_ref", retryable=False))

    store = InMemoryDefinitionStore()

    result = await _call(handler, _arguments(), store)

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["retry_mode"] != "retry_after_delay"
    assert await store.get(_SPEC["spec_id"], schema_version=1) is None


async def test_an_answer_whose_definition_does_not_hash_is_refused_and_stores_nothing() -> None:
    envelope = copy.deepcopy(_RECORDED)
    envelope["parts"][0]["spec"]["definition"]["identity"]["forged"] = True
    store = InMemoryDefinitionStore()

    result = await _call(_recorded_answer([], envelope), _arguments(), store)

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "capability_unavailable"
    assert await store.get(_SPEC["spec_id"], schema_version=1) is None


async def test_a_named_group_is_posted_beside_its_identity() -> None:
    """A Spec whose role was asked for as a set posts that set beside its identity,
    as Search's `dataset_resubmit` takes it, so the answer names the set again."""
    posted: list[dict[str, Any]] = []
    groups = {"observationAbout": {"ref": "africa", "label": "Africa"}}

    result = await _call(
        _recorded_answer(posted), _arguments(entity_groups=groups), InMemoryDefinitionStore()
    )

    assert result.is_error is False
    (body,) = posted
    (entry,) = body["input"]["entries"]
    assert entry["entity_groups"] == groups


# A switch resubmit as the dfo-apis Search app answers it: the scope's base
# identity posted with its scope entries, the definite part, and the 422 for
# an option the part does not offer.
_SWITCH = json.loads(
    (
        Path(__file__).parent.parent / "fixtures" / "definitions" / "resubmit_scope_switch.json"
    ).read_text()
)


async def test_scope_entries_are_posted_with_the_base_identity_and_the_compiled_spec_is_stored() -> (
    None
):
    posted: list[dict[str, Any]] = []
    (entry,) = _SWITCH["request"]["input"]["entries"]
    spec = _SWITCH["response"]["parts"][0]["spec"]
    store = InMemoryDefinitionStore()

    result = await _call(
        _recorded_answer(posted, _SWITCH["response"]),
        {
            "spec_id": entry["variable_text"],
            "identity": entry["identity"],
            "scope_entries": entry["scope_entries"],
        },
        store,
    )

    assert result.is_error is False
    assert posted == [_SWITCH["request"]]
    held = await store.get(spec["spec_id"], schema_version=1)
    assert held is not None
    assert json.loads(held.canonical_bytes) == spec["definition"]["identity"]


@pytest.mark.parametrize("entries", [True, False], ids=["with-entries", "no-entries"])
async def test_a_whole_request_is_posted_beside_the_scope_entries(entries: bool) -> None:
    """A whole request posts the part's scope entries beside `whole`, and an empty list
    where the part has none, since Search reads the whole beside them."""
    posted: list[dict[str, Any]] = []
    (entry,) = _SWITCH["request"]["input"]["entries"]

    await _call(
        _recorded_answer(posted, _SWITCH["response"]),
        {
            "spec_id": entry["variable_text"],
            "identity": entry["identity"],
            **({"scope_entries": entry["scope_entries"]} if entries else {}),
            "whole": {"axis": "provider"},
        },
        InMemoryDefinitionStore(),
    )

    (sent,) = posted[0]["input"]["entries"]
    assert (sent["scope_entries"], sent["whole"]) == (
        entry["scope_entries"] if entries else [],
        {"axis": "provider"},
    )


async def test_a_whole_on_an_axis_search_does_not_derive_is_refused_unposted() -> None:
    posted: list[dict[str, Any]] = []
    (entry,) = _SWITCH["request"]["input"]["entries"]

    result = await _call(
        _recorded_answer(posted, _SWITCH["response"]),
        {
            "spec_id": entry["variable_text"],
            "identity": entry["identity"],
            "whole": {"axis": "sector"},
        },
        InMemoryDefinitionStore(),
    )

    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert posted == []


@pytest.mark.parametrize(
    ("extensions", "fix"),
    [
        pytest.param({}, {}, id="no-cause"),
        # A whole request's refusal names its cause and the options that derive.
        pytest.param(
            {
                "pointer": "/input/entries/0/whole",
                "cause": {"code": "part_outside_whole", "entities": []},
                "alternatives": [{"ref": "donor:members", "label": "every donor"}],
            },
            {
                "cause": "part_outside_whole",
                "alternatives": [{"ref": "donor:members", "label": "every donor"}],
            },
            id="cause-and-alternatives",
        ),
    ],
)
async def test_a_scope_entry_search_refuses_names_search_s_code(
    extensions: dict[str, Any], fix: dict[str, Any]
) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            422,
            content=json.dumps({**_SWITCH["refusal"], **extensions}).encode(),
            headers={"content-type": "application/problem+json"},
        )

    (entry,) = _SWITCH["request"]["input"]["entries"]
    result = await _call(
        handler,
        {
            "spec_id": entry["variable_text"],
            "identity": entry["identity"],
            "scope_entries": entry["scope_entries"],
        },
        InMemoryDefinitionStore(),
    )

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["upstream_code"] == "requested_option_unavailable"
    assert {
        key: value
        for key, value in result.structured_content["fix"].items()
        if key in ("cause", "alternatives")
    } == fix


async def test_an_invalid_resolve_names_resolve_definition() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            400, content=_problem_body(code="request_invalid", retryable=False, pointer="/input")
        )

    (entry,) = _SWITCH["request"]["input"]["entries"]
    result = await _call(
        handler,
        {"spec_id": entry["variable_text"], "identity": entry["identity"]},
        InMemoryDefinitionStore(),
    )

    assert result.structured_content is not None
    assert result.structured_content["code"] == "request_invalid"
    assert result.structured_content["fix"]["tool"] == "resolve_definition"
    assert result.structured_content["fix"]["accepted"][0] == "spec_id"
    assert "scope_entries" in result.structured_content["fix"]["accepted"]
