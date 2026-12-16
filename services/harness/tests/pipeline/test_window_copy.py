"""`harness.pipeline.window_copy.read_as_stored`: a `get_data` call's edit read as
route 5's copy of the dataset under it, and refused under the code that says why where
dfo-apis stores no readable copy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from harness.pipeline.window_copy import read_as_stored

_SPEC = f"spec_{'a' * 32}"
_COPY = f"spec_{'c' * 32}"
_KENYA_DEFINITION = {
    "identity_version": 2,
    "roles": {"destination": ["country/KEN"]},
    "open_roles": [],
    "window": {"kind": "range", "from": 2010, "to": 2022},
}
_WINDOW_EDIT = {"set": {"window": {"kind": "range", "from": 2015, "to": 2020}}}
_PLACES_EDIT = {"set": {"roles": {"recipient": ["country/UGA"]}}}
_UNAVAILABLE = {"status": 503, "code": "upstream_unavailable", "action": "retry"}
# An edit naming a place by its spoken name, and route 5's refusal of the node.
_TOGO_EDIT = {"set": {"roles": {"recipient": ["Togo"]}}}
_UNRESOLVABLE = {
    "status": 422,
    "code": "member_not_resolvable",
    "action": "fix",
    "detail": "No node Togo.",
    "pointer": "/set/roles/recipient/0",
}


def _copy_part() -> dict[str, Any]:
    """The recorded route 4 part answering health aid, naming `_COPY` as its dataset."""
    answer = json.loads(
        (
            Path(__file__).parents[1]
            / "fixtures/answers_v2/answer-definite-fetch.exchanges_0_response_json.json"
        ).read_text()
    )
    (part,) = answer["parts"]
    return {**part, "dataset": {**part["dataset"], "id": _COPY}}


class _Apis:
    """dfo-apis storing `_COPY` for any route 5 edit, or answering `edit_refused` (a
    `/v2` problem), describing it on route 4, and serving its definition on route 6, or
    answering `definition_refused`."""

    def __init__(
        self,
        *,
        edit_refused: dict[str, Any] | None = None,
        definition_refused: dict[str, Any] | None = None,
    ) -> None:
        self.edit_refused = edit_refused
        self.definition_refused = definition_refused

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/v2/datasets":
            if self.edit_refused is not None:
                return httpx2.Response(self.edit_refused["status"], json=self.edit_refused)
            return httpx2.Response(201, json={"id": _COPY, "definition": _KENYA_DEFINITION})
        if request.method == "GET":
            if self.definition_refused is not None:
                refused = self.definition_refused
                return httpx2.Response(refused["status"], json=refused)
            return httpx2.Response(200, json={"id": _COPY, "definition": _KENYA_DEFINITION})
        return httpx2.Response(200, json={"release": "r", "parts": [_copy_part()]})


async def _read(
    apis: _Apis | None, edit: dict[str, Any] = _WINDOW_EDIT
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """`read_as_stored`'s answer to `_SPEC` fetched under `edit` against `apis`, `None`
    for no client, and each call it made of `get_data`."""
    reads: list[dict[str, Any]] = []

    async def get_data(sent: dict[str, Any]) -> dict[str, Any]:
        reads.append(sent)
        return {"outcome": "ok"}

    if apis is not None:
        set_record_lookup(
            LiveApisClient(
                base_url="http://apis.test", transport=httpx2.MockTransport(apis), max_attempts=1
            )
        )
    try:
        answer, _ = await read_as_stored({"spec_id": _SPEC, "edit": edit}, get_data)
    finally:
        await reset_record_lookup()
    return answer, reads


@pytest.mark.parametrize(
    ("apis", "code", "retry_mode", "logged", "edit"),
    [
        (
            _Apis(edit_refused=_UNAVAILABLE),
            "transient_unavailable",
            "retry_after_delay",
            False,
            _WINDOW_EDIT,
        ),
        (
            _Apis(definition_refused=_UNAVAILABLE),
            "transient_unavailable",
            "retry_after_delay",
            False,
            _WINDOW_EDIT,
        ),
        (
            _Apis(edit_refused={"status": 404, "code": "not_found", "action": "stop"}),
            "tool_not_configured",
            "do_not_retry",
            True,
            _WINDOW_EDIT,
        ),
        (None, "tool_not_configured", "do_not_retry", True, _WINDOW_EDIT),
        (
            _Apis(
                edit_refused={
                    "status": 400,
                    "code": "request_invalid",
                    "action": "fix",
                    "pointer": "/set/window",
                }
            ),
            "request_invalid",
            "correct_and_retry",
            False,
            _WINDOW_EDIT,
        ),
        (
            _Apis(edit_refused={"status": 404, "code": "dataset_unknown", "action": "stop"}),
            "dataset_unknown",
            "do_not_retry",
            False,
            _WINDOW_EDIT,
        ),
        (
            _Apis(
                edit_refused={
                    "status": 400,
                    "code": "requested_option_unavailable",
                    "action": "fix",
                    "pointer": "/set/roles/recipient",
                }
            ),
            "requested_option_unavailable",
            "correct_and_retry",
            False,
            _PLACES_EDIT,
        ),
        (
            _Apis(definition_refused=_UNAVAILABLE),
            "transient_unavailable",
            "retry_after_delay",
            False,
            _PLACES_EDIT,
        ),
        (
            _Apis(edit_refused=_UNRESOLVABLE),
            "member_not_resolvable",
            "correct_and_retry",
            False,
            _TOGO_EDIT,
        ),
    ],
    ids=[
        "edit-unavailable",
        "definition-unavailable",
        "route-group-absent",
        "no-client",
        "window-refused",
        "dataset-unknown",
        "places-refused",
        "places-definition-unavailable",
        "node-unresolvable",
    ],
)
async def test_an_edit_dfo_apis_did_not_copy_is_refused_under_the_code_that_says_why(
    apis: _Apis | None,
    code: str,
    retry_mode: str,
    logged: bool,
    edit: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Health aid to Kenya, stored over 2010 to 2022, fetched over 2015 to 2020 or to
    Uganda: where dfo-apis stores no readable copy, `get_data` is not called and the
    refusal states a transient fault as retryable, the deployment's fault as
    `tool_not_configured` (logged as an error), and any other refusal under route 5's
    own code."""
    answer, reads = await _read(apis, edit)

    assert reads == []
    refusal = answer["refusal"]
    assert (refusal["code"], refusal["retry_mode"]) == (code, retry_mode)
    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    assert bool(errors) == logged


async def test_a_node_route_5_cannot_resolve_is_named_in_the_refusal() -> None:
    """Route 5's refusal of a node it cannot resolve names the member of the edit at
    fault, so the model corrects that node."""
    answer, _ = await _read(_Apis(edit_refused=_UNRESOLVABLE), _TOGO_EDIT)

    assert '/edit/set/roles/recipient/0 is "Togo"' in answer["refusal"]["message"]


async def test_a_window_dfo_apis_copied_is_read_from_the_copy() -> None:
    """The control: route 5 stores the copy, and `get_data` reads it with no edit."""
    answer, reads = await _read(_Apis())

    assert answer == {"outcome": "ok"}
    assert reads == [{"spec_id": _COPY}]


_BASE = f"spec_{'0' * 32}"
_DEFINITION = {
    "identity_version": 2,
    "shape": {"measure": "amount", "population_type": "FinancialFlow"},
    "roles": {"provider": ["country/FRA"], "recipient": ["country/KEN"]},
    "open_roles": ["sector"],
    "facets": {"provenance": "provenance/A"},
    "window": {"kind": "range", "from": 2015, "to": 2020},
}
_PART = {
    "status": "definite",
    "dataset": {"id": _COPY, "href": f"/v2/datasets/{_COPY}"},
    "sentence": "France's aid to Uganda",
    "alternatives": [],
}


class _Route5:
    """dfo-apis storing every route 5 edit as `_COPY`, describing it with `_PART` on
    route 4 and serving `_DEFINITION` on route 6, recording each request."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        if request.method == "GET":
            return httpx2.Response(200, json={"id": _COPY, "definition": _DEFINITION})
        if request.url.path == "/v2/datasets":
            return httpx2.Response(201, json={"id": _COPY, "kind": "base"})
        return httpx2.Response(200, json={"release": "r" * 64, "parts": [_PART]})


# The arguments of a `get_data` call besides its dataset and edit.
_UNEDITED = {"stat_vars": "sum", "place_types": True, "party_totals": "cut"}


async def _read_route5(sent: dict[str, Any]) -> tuple[Any, Any, list[Any], _Route5]:
    """`read_as_stored`'s answer to `sent` against `_Route5`, the copy it read, each
    `get_data` call it made, and the apis double."""
    apis = _Route5()
    calls: list[dict[str, Any]] = []

    async def get_data(call: dict[str, Any]) -> dict[str, Any]:
        calls.append(call)
        return {"outcome": "ok"}

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(apis), max_attempts=1
        )
    )
    try:
        data, copied = await read_as_stored(sent, get_data)
    finally:
        await reset_record_lookup()
    return data, copied, calls, apis


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(
            {"set": {"roles": {"recipient": ["country/UGA"]}}, "clear": ["open_roles.sector"]},
            id="places",
        ),
        pytest.param({"set": {"facets": {"measurement_method": None}}}, id="facet-unbound"),
        pytest.param({"clear": ["roles.provider"]}, id="clear-only"),
    ],
)
async def test_an_edit_reads_route_5s_copy_under_it_with_no_edit_sent(
    edit: dict[str, Any],
) -> None:
    """Route 5 is posted the edit as written, its base the call's dataset, and
    `get_data` reads the copy as stored with every other argument of the call. The
    copy is held with the definition route 6 stores for it."""
    data, copied, calls, apis = await _read_route5({"spec_id": _BASE, "edit": edit, **_UNEDITED})

    assert copied is not None
    assert (data, copied.spec_id, calls) == (
        {"outcome": "ok"},
        _COPY,
        [{"spec_id": _COPY, **_UNEDITED}],
    )
    assert (copied.windowed_from, copied.identity) == (_BASE, _DEFINITION)
    assert apis.requests[0] == ("POST", "/v2/datasets", {"base": _BASE, **edit})


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param({"set": {"facets": {"measurementMethod": "m/1"}}}, id="frame-column-facet"),
        pytest.param({"set": {"roles": {"destination": ["country/UGA"]}}}, id="axis-for-role"),
        pytest.param({"entities": {"recipient": ["Uganda"]}}, id="version-1-scope"),
        pytest.param({}, id="no-change"),
    ],
)
async def test_an_edit_outside_route_5s_contract_is_refused_to_correct_and_posts_nothing(
    edit: dict[str, Any],
) -> None:
    """An edit route 5 would refuse is refused where it is built, `request_invalid` to
    correct and retry, and neither route 5 nor `get_data` is called."""
    data, copied, calls, apis = await _read_route5({"spec_id": _BASE, "edit": edit})

    assert (copied, calls, apis.requests) == (None, [], [])
    assert (data["refusal"]["code"], data["refusal"]["retry_mode"]) == (
        "request_invalid",
        "correct_and_retry",
    )


async def test_a_call_with_no_edit_reads_the_dataset_itself() -> None:
    data, copied, calls, apis = await _read_route5({"spec_id": _BASE, **_UNEDITED})

    assert (data, copied, calls, apis.requests) == (
        {"outcome": "ok"},
        None,
        [{"spec_id": _BASE, **_UNEDITED}],
        [],
    )
