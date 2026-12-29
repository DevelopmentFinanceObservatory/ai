"""Tests for `describe_nodes` over the typed node batch: envelopes, batching and dedup."""

from __future__ import annotations

from typing import Any

import httpx2
import pytest
from common.apis.dcid import bare_dcid
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.errors import UpstreamError
from data_mcp.upstream.graph_wire import CountryNode, NotHeldEntry, StatVarNode
from data_mcp.upstream.nodes import describe_nodes
from pydantic import ValidationError
from testkit.net import no_network  # noqa: F401 -- imported for its autouse fixture
from testkit.stub_transport import off_contract
from testkit.v2_contract import problem_response

from ..support.node_fixtures import (
    NODE_FIXTURES,
    country_node,
    load_node_fixture,
    node_fixture,
    typed_node_item,
    typed_nodes_handler,
)
from ..support.upstream_client import SyncHandler, _client

pytestmark = pytest.mark.usefixtures("native_readers")


async def _describe(handler: SyncHandler, dcids: list[str]) -> dict[str, Any]:
    async with _client(handler) as upstream:
        client_holder.set_client(upstream)
        return await describe_nodes(dcids)


async def _describe_one(payload: dict[str, Any]) -> Any:
    outcomes = await _describe(typed_nodes_handler(lambda _dcid: payload), [payload["ref"]])
    return outcomes[payload["ref"]]


# The envelopes


@pytest.mark.parametrize("fixture_name", NODE_FIXTURES)
async def test_each_fixture_round_trips_as_its_kind(fixture_name: str) -> None:
    payload = load_node_fixture(fixture_name)

    outcome = await _describe_one(payload)

    assert outcome == node_fixture(fixture_name)
    assert outcome.kind == payload["kind"]
    assert outcome.model_dump(mode="json", by_alias=True) == payload


@pytest.mark.parametrize("fixture_name", NODE_FIXTURES)
async def test_a_node_with_a_null_label_still_describes(fixture_name: str) -> None:
    # The envelope types `label` as nullable on every kind.
    outcome = await _describe_one({**load_node_fixture(fixture_name), "label": None})

    assert outcome.label is None


async def test_a_stat_var_with_no_availability_still_describes() -> None:
    # A failed profile read or an unloaded coverage index serves `availability: null`.
    payload = load_node_fixture("node_stat_var")
    payload["stat_var"] = {**payload["stat_var"], "availability": None}

    outcome = await _describe_one(payload)

    assert isinstance(outcome, StatVarNode)
    assert outcome.stat_var.availability is None


def _off_contract_batch(detail: dict[str, Any], *, reason: str) -> SyncHandler:
    """Answer one item holding `detail`, which the pinned contract does not admit."""
    item = {**typed_node_item(detail), "detail": detail}
    reply = httpx2.Response(200, json={"mode": "batch", "items": [item]})
    return lambda _request: off_contract(reply, reason=reason)


async def test_unknown_field_in_payload_is_dropped() -> None:
    payload = {**load_node_fixture("node_stat_var"), "an_unreviewed_field": "surprise"}
    handler = _off_contract_batch(payload, reason="a later dfo-apis adds a member")

    outcomes = await _describe(handler, [payload["ref"]])

    outcome = outcomes[payload["ref"]]
    assert isinstance(outcome, StatVarNode)
    assert not hasattr(outcome, "an_unreviewed_field")


async def test_unrecognised_kind_raises_validation_error() -> None:
    payload = {**load_node_fixture("node_country"), "kind": "something_new"}
    handler = _off_contract_batch(payload, reason="a later dfo-apis adds a kind")

    with pytest.raises(ValidationError, match="something_new"):
        await _describe(handler, ["country/KEN"])


async def test_an_answer_with_fewer_entries_than_dcids_raises_value_error() -> None:
    def handler(_request: httpx2.Request) -> httpx2.Response:
        items = [typed_node_item(country_node("country/KEN"))]
        return httpx2.Response(200, json={"mode": "batch", "items": items})

    with pytest.raises(ValueError, match="zip"):
        await _describe(handler, ["country/KEN", "country/UGA"])


# The requests


async def test_eight_dcids_come_back_keyed_by_dcid_from_one_request() -> None:
    dcids = [f"country/{i:03d}" for i in range(8)]
    requests: list[list[str]] = []

    outcomes = await _describe(typed_nodes_handler(country_node, requests), dcids)

    assert requests == [dcids]
    assert [outcome.ref for outcome in outcomes.values()] == list(outcomes) == dcids


async def test_more_dcids_than_one_batch_takes_split_into_batches_of_fifty() -> None:
    dcids = [f"country/{i:03d}" for i in range(120)]
    requests: list[list[str]] = []

    outcomes = await _describe(typed_nodes_handler(country_node, requests), dcids)

    assert sorted(len(batch) for batch in requests) == [20, 50, 50]
    assert list(outcomes) == dcids


async def test_a_failed_batch_fails_the_call() -> None:
    serve = typed_nodes_handler(country_node)

    def handler(request: httpx2.Request) -> httpx2.Response:
        if len(request.url.params.get_list("id")) == 50:
            return problem_response("service_unavailable", retry_after=0)
        return serve(request)

    with pytest.raises(UpstreamError) as raised:
        await _describe(handler, [f"country/{i:03d}" for i in range(60)])

    assert raised.value.code == "service_unavailable"


@pytest.mark.parametrize(
    ("refs", "sent"),
    [
        pytest.param(
            ["country/KEN", "humanitarian aid", "dcid:country/DEU", "country/DEU", "a" * 513],
            [["country/KEN", "country/DEU"]],
            id="mixed",
        ),
        pytest.param(["humanitarian aid"], [], id="none-is-a-dcid"),
        pytest.param([], [], id="none-asked"),
        pytest.param(
            ["country/KEN", "country/KEN", "country/UGA"],
            [["country/KEN", "country/UGA"]],
            id="repeated",
        ),
    ],
)
async def test_only_distinct_dcids_are_sent_and_the_rest_answer_not_held(
    refs: list[str], sent: list[list[str]]
) -> None:
    requests: list[list[str]] = []

    outcomes = await _describe(typed_nodes_handler(country_node, requests), refs)

    assert requests == sent
    assert list(outcomes) == list(dict.fromkeys(refs))
    asked = {dcid for batch in sent for dcid in batch}
    for ref, outcome in outcomes.items():
        if bare_dcid(ref) in asked:
            assert isinstance(outcome, CountryNode)
        else:
            assert outcome == NotHeldEntry(ref=ref, status="not_held")
