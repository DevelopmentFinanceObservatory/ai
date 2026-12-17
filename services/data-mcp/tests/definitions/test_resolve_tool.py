"""Tests for `resolve_definition`: one stored dataset edited on dfo-apis' route 5 and
described on route 4."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from data_mcp.definitions.resolve_tool import RESOLVE_READ_TIMEOUT_S
from data_mcp.server import mcp
from data_mcp.upstream import holder as client_holder
from fastmcp import Client
from fastmcp.client.client import CallToolResult

from ..support.upstream_client import Handler, _client

# A route 4 answer the generator projected from a recorded search: one definite part.
_RECORDED = json.loads(
    (
        Path(__file__).parent.parent
        / "fixtures-v2"
        / "dataset--series-gdp-ghana--answers--fbb7e0f471d6351a.answer_meta_org_one_dfo_1search_envelope.json"
    ).read_text()
)
_BASE = "spec_" + "a" * 32
_EDITED = _RECORDED["parts"][0]["dataset"]["id"]
_SENTENCE = _RECORDED["parts"][0]["sentence"]


def _described() -> dict[str, Any]:
    """The recorded answer describing one dataset, as route 4 answers a `base` body."""
    described = copy.deepcopy(_RECORDED)
    described["parts"] = described["parts"][:1]
    return described


def _problem(status: int, code: str, action: str, **extra: Any) -> httpx2.Response:
    return httpx2.Response(
        status,
        json={"code": code, "action": action, "status": status, "detail": "because", **extra},
        headers={"Content-Type": "application/problem+json"},
    )


class _Apis:
    """A fake of route 5 and route 4 that records each body posted, with its read timeout."""

    def __init__(self, *, stored: httpx2.Response | None = None) -> None:
        self.stored = stored or httpx2.Response(201, json={"id": _EDITED, "kind": "base"})
        self.posted: list[tuple[str, dict[str, Any]]] = []
        self.read_timeouts: list[float] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.posted.append((request.url.path, json.loads(request.content)))
        self.read_timeouts.append(request.extensions["timeout"]["read"])
        if request.url.path == "/v2/datasets":
            return self.stored
        assert request.url.path == "/v2/search/resolve"
        return httpx2.Response(200, json=_described())


def _route_5_members(arguments: dict[str, Any]) -> dict[str, Any]:
    """`arguments` as route 5's edit body names them: `scope_options` is `options`."""
    return {"options" if key == "scope_options" else key: value for key, value in arguments.items()}


async def _call(handler: Handler, arguments: dict[str, Any]) -> CallToolResult:
    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        async with Client(mcp) as client:
            return await client.call_tool("resolve_definition", arguments, raise_on_error=False)


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param({"scope_options": ["provider:inclusive"]}, id="options"),
        pytest.param(
            {"clear": ["open_roles.debt-creditor", "roles.counterpart.area", "roles.dc/Côte"]},
            id="role-nouns",
        ),
        pytest.param(
            {
                "set": {"window": {"kind": "range", "from": 2015, "to": 2020}},
                "clear": ["roles.recipient"],
            },
            id="set-and-clear",
        ),
    ],
)
async def test_an_edit_is_stored_on_route_5_and_the_stored_dataset_described(
    edit: dict[str, Any],
) -> None:
    apis = _Apis()

    result = await _call(apis, {"spec_id": _BASE, **edit})

    assert result.is_error is False, result.structured_content
    assert apis.posted == [
        ("/v2/datasets", {"base": _BASE, **_route_5_members(edit)}),
        ("/v2/search/resolve", {"base": _EDITED}),
    ]
    assert result.structured_content == {
        "spec_id": _EDITED,
        "sentence": _SENTENCE,
        "status": "definite",
    }
    assert result.meta is not None
    assert result.meta[SEARCH_ANSWER_META_KEY] == _described()
    # A describe may walk a family's whole subject set, past the read timeout a search waits.
    assert apis.read_timeouts == [pytest.approx(RESOLVE_READ_TIMEOUT_S, abs=0.01)] * 2


@pytest.mark.parametrize("path", ["roles.a:b", "open_roles.a b", "facets.debt-creditor"])
async def test_invalid_clear_paths_never_reach_route_5(path: str) -> None:
    apis = _Apis()
    result = await _call(apis, {"spec_id": _BASE, "clear": [path]})
    assert result.is_error
    assert apis.posted == []


async def test_a_dataset_with_no_edit_is_described_as_it_stands() -> None:
    apis = _Apis()

    result = await _call(apis, {"spec_id": _BASE})

    assert result.is_error is False, result.structured_content
    assert apis.posted == [("/v2/search/resolve", {"base": _BASE})]
    assert result.structured_content is not None
    assert result.structured_content["spec_id"] == _BASE


async def test_an_option_dfo_apis_cannot_apply_refuses_under_its_code_and_is_not_described() -> (
    None
):
    alternatives = [
        {
            "relation": "edit",
            "label": "official donors only",
            "edit": {"base": _BASE, "options": ["provider:official"]},
        }
    ]
    apis = _Apis(
        stored=_problem(
            422,
            "requested_option_unavailable",
            "fix",
            pointer="/options/0",
            cause="option_not_covered",
            alternatives=alternatives,
        )
    )

    result = await _call(apis, {"spec_id": _BASE, "scope_options": ["provider:inclusive"]})

    assert result.is_error is True
    refusal = result.structured_content
    assert refusal is not None
    assert (refusal["code"], refusal["upstream_code"]) == (
        "upstream_error",
        "requested_option_unavailable",
    )
    assert (refusal["fix"]["cause"], refusal["fix"]["alternatives"]) == (
        "option_not_covered",
        alternatives,
    )
    assert [path for path, _ in apis.posted] == ["/v2/datasets"]


async def test_an_invalid_edit_names_resolve_definition_and_its_arguments() -> None:
    apis = _Apis(stored=_problem(400, "request_invalid", "fix", pointer="/base"))

    result = await _call(apis, {"spec_id": _BASE, "clear": ["roles.recipient"]})

    refusal = result.structured_content
    assert refusal is not None
    assert refusal["code"] == "request_invalid"
    assert refusal["fix"]["tool"] == "resolve_definition"
    assert refusal["fix"]["problems"] == ["spec_id: because"]
    assert refusal["fix"]["accepted"] == ["spec_id", "scope_options", "set", "clear"]


async def test_an_unmounted_datasets_route_refuses_naming_its_setting_and_no_retry() -> None:
    apis = _Apis(stored=_problem(404, "not_found", "stop"))

    result = await _call(apis, {"spec_id": _BASE, "clear": ["roles.recipient"]})

    refusal = result.structured_content
    assert refusal is not None
    assert (refusal["code"], refusal["retry_mode"]) == ("capability_unavailable", "do_not_retry")
    assert "DFO_V2_MOUNT_DATASETS" in json.dumps(refusal)
    assert [path for path, _ in apis.posted] == ["/v2/datasets"]


async def test_the_tool_takes_no_identity_entries_or_whole() -> None:
    async with Client(mcp) as client:
        (tool,) = [t for t in await client.list_tools() if t.name == "resolve_definition"]

    assert sorted(tool.input_schema["properties"]) == ["clear", "scope_options", "set", "spec_id"]
