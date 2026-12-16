"""`harness.pipeline.window_copy.read_as_stored`: a `get_data` call's scope read as
route 5's copy of the dataset under it."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from harness.pipeline.window_copy import read_as_stored

_BASE = f"spec_{'0' * 32}"
_COPY = f"spec_{'c' * 32}"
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


# The arguments of a `get_data` call besides its dataset and scope.
_UNSCOPED = {"stat_vars": "sum", "place_types": True, "party_totals": "cut"}


@pytest.mark.parametrize(
    ("scope", "edit"),
    [
        pytest.param(
            {"entities": {"destination": ["dcid:country/UGA"], "provider": ["dcid:country/FRA"]}},
            {"set": {"roles": {"recipient": ["country/UGA"], "provider": ["country/FRA"]}}},
            id="places",
        ),
        pytest.param(
            {"entities": {"recipient": ["dcid:country/UGA"], "sector": ["dcid:S1"]}},
            {
                "set": {"roles": {"recipient": ["country/UGA"], "sector": ["S1"]}},
                "clear": ["roles.provider", "open_roles.sector"],
            },
            id="places-replace-whole",
        ),
        pytest.param(
            {"facets": {"provenance": {"ref": "provenance/B"}}},
            {"set": {"facets": {"provenance": "provenance/B"}}},
            id="facets",
        ),
        pytest.param(
            {
                "entities": {"recipient": ["dcid:country/UGA"], "provider": ["dcid:country/FRA"]},
                "window": {"kind": "range", "start_year": 2010, "end_year": 2024},
            },
            {
                "set": {
                    "roles": {"recipient": ["country/UGA"], "provider": ["country/FRA"]},
                    "window": {"kind": "range", "from": 2010, "to": 2024},
                }
            },
            id="places-and-window",
        ),
    ],
)
async def test_a_scope_reads_route_5s_copy_under_it_with_no_scope_sent(
    scope: dict[str, Any], edit: dict[str, Any]
) -> None:
    """Each scope member replaces that member of the stored definition: route 5 is
    posted one edit with the roles by their definition nouns, the facets by node and
    the window as a `/v2` window, clearing what the scope leaves out, and `get_data`
    reads the copy as stored with every other argument of the call. The copy is held
    with the definition route 6 stores for it."""
    apis = _Route5()
    sent: list[dict[str, Any]] = []

    async def get_data(call: dict[str, Any]) -> dict[str, Any]:
        sent.append(call)
        return {"outcome": "ok"}

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(apis), max_attempts=1
        )
    )
    try:
        data, copied = await read_as_stored(
            {"spec_id": _BASE, "scope": scope, **_UNSCOPED}, get_data, definition=_DEFINITION
        )
    finally:
        await reset_record_lookup()

    assert copied is not None
    assert (data, copied.spec_id, sent) == (
        {"outcome": "ok"},
        _COPY,
        [{"spec_id": _COPY, **_UNSCOPED}],
    )
    assert (copied.windowed_from, copied.identity) == (_BASE, _DEFINITION)
    assert apis.requests[0] == ("POST", "/v2/datasets", {"base": _BASE, **edit})


@pytest.mark.parametrize(
    ("scope", "code"),
    [
        pytest.param(
            {"entities": {"recipient": ["Uganda"]}}, "request_invalid", id="place-by-name"
        ),
        pytest.param(
            {
                "entities": {"recipient": ["dcid:country/KEN"], "provider": ["dcid:country/FRA"]},
                "facets": {"provenance": {"ref": "provenance/A"}},
                "window": {"kind": "range", "start_year": 2015, "end_year": 2020},
            },
            None,
            id="scope-restating-the-definition",
        ),
    ],
)
async def test_a_scope_route_5_cannot_or_need_not_copy_posts_no_edit(
    scope: dict[str, Any], code: str | None
) -> None:
    """A place named by anything but its `dcid:` node is refused `request_invalid`,
    since route 5 stores any text as a node, and a scope the definition states already
    reads the dataset itself: neither posts an edit."""
    apis = _Route5()
    sent: list[dict[str, Any]] = []

    async def get_data(call: dict[str, Any]) -> dict[str, Any]:
        sent.append(call)
        return {"outcome": "ok"}

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(apis), max_attempts=1
        )
    )
    try:
        data, copied = await read_as_stored(
            {"spec_id": _BASE, "scope": scope}, get_data, definition=_DEFINITION
        )
    finally:
        await reset_record_lookup()

    assert (copied, apis.requests) == (None, [])
    if code is None:
        assert sent == [{"spec_id": _BASE}]
    else:
        assert (data["refusal"]["code"], sent) == (code, [])
