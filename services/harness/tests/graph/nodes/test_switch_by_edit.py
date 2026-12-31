"""A switch of a source holding a `/v2` part posts the ready edit its alternative
carries to route 5 and describes the dataset stored on route 4, over route 4 answers
dfo-apis' client scenarios record (`tests/fixtures/answers_v2`)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from harness.agents.planner.reads.source_reads import _Compiled, _edited_on
from harness.agents.planner.submit.alignment.pins import Realignment
from harness.cards.records.text import SearchReading
from harness.graph.nodes.switch import SwitchFailedError, _described, _edited, _EditTarget
from harness.pipeline.surface.tool_surface import ProgressCallback, ToolCallResult
from harness.plan.search.alternatives import (
    SETTLED_AXES_BLOCK_KEY,
    SWITCHED,
    part_alternatives,
)
from testkit.stub_transport import StubTransport
from testkit.v2_contract import dataset_created, problem_response

_ANSWERS = Path(__file__).parents[2] / "fixtures" / "answers_v2"


def _answer(name: str) -> dict[str, Any]:
    return json.loads((_ANSWERS / f"{name}_response_json.json").read_text())


# A gross disbursements part offering the inclusive provider option, and the answer
# describing a dataset counted on it.
_BEFORE = _answer("answer-definite-fetch.exchanges_0")
_AFTER = _answer("choose-part-by-mention.exchanges_1")
_PART = _BEFORE["parts"][0]

# The detail of the `upstream_unavailable` problem a read the scenarios hold no answer for is refused with.
_UNRECORDED = "the scenarios hold no answer for this read"


@pytest.fixture
async def requests() -> AsyncIterator[list[httpx2.Request]]:
    """dfo-apis storing every edit as `_AFTER`'s dataset and describing it as `_AFTER`.
    The scenarios record no route 6 definition or route 7 currencies for it, so those
    reads are answered as an apis that did not answer."""
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.method == "GET":
            return problem_response("upstream_unavailable", detail=_UNRECORDED)
        if request.url.path == "/v2/datasets":
            return dataset_created(_AFTER["parts"][0]["dataset"]["id"])
        return httpx2.Response(200, json=_AFTER)

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(handler, apis="http://apis.test"),
            max_attempts=1,
        )
    )
    yield seen
    await reset_record_lookup()


def _target() -> _EditTarget:
    reading = SearchReading(text="ODA", status="definite", spec_id=_PART["dataset"]["id"])
    return _EditTarget(
        pin=_PART["dataset"]["id"], reading=reading, dataset=_PART["dataset"]["id"], part=_PART
    )


async def test_a_switch_posts_the_alternatives_edit_and_holds_the_described_part(
    requests: list[httpx2.Request],
) -> None:
    option = part_alternatives(_PART).option("flow_scope:inclusive")
    assert option is not None

    edited = await _edited(
        _target(), state={}, axis="flow_scope", option_id=option.id, label=option.label
    )

    post, describe = [r for r in requests if r.method == "POST"]
    assert [r.url.path for r in requests if r.method == "GET"] == [
        f"/v2/datasets/{edited.spec_id}",
        f"/v2/datasets/{edited.spec_id}/options",
    ]
    assert json.loads(post.content) == option.edit
    assert json.loads(describe.content) == {"base": edited.spec_id}
    assert edited.spec_id == _AFTER["parts"][0]["dataset"]["id"]
    block = edited.digest["spec_block"]
    assert block[SETTLED_AXES_BLOCK_KEY]["flow_scope"] == SWITCHED
    assert block[SETTLED_AXES_BLOCK_KEY]["sector"] == "asked"
    assert edited.digest["part_digests"][0]["variable"] == "ODA"


async def test_a_switch_to_an_option_with_no_edit_posts_nothing(
    requests: list[httpx2.Request],
) -> None:
    with pytest.raises(SwitchFailedError) as raised:
        await _edited(
            _target(), state={}, axis="flow_scope", option_id="flow_scope:contributions", label="x"
        )

    assert raised.value.code == "requested_option_unavailable"
    assert requests == []


async def test_an_alignment_compiles_its_input_through_the_options_edit(
    requests: list[httpx2.Request],
) -> None:
    realignment = Realignment(
        spec_id=_PART["dataset"]["id"],
        option_ids=("flow_scope:inclusive",),
        requirement_id="r",
        step_id="s",
    )

    compiled = await _edited_on(_PART, realignment.option_ids, realignment)

    assert isinstance(compiled, _Compiled)
    option = part_alternatives(_PART).option("flow_scope:inclusive")
    assert option is not None
    (post, _) = [r for r in requests if r.method == "POST"]
    assert json.loads(post.content) == option.edit
    assert compiled.spec_id == _AFTER["parts"][0]["dataset"]["id"]
    assert compiled.answer == _AFTER


async def test_an_alignment_onto_options_its_input_already_counts_is_that_input(
    requests: list[httpx2.Request],
) -> None:
    """A compile onto options the part already counts posts nothing and is the part
    itself, with no resolve time."""
    active = tuple(
        option.id for axis in part_alternatives(_PART).axes if (option := axis.active) is not None
    )
    assert active
    realignment = Realignment(
        spec_id=_PART["dataset"]["id"], option_ids=active, requirement_id="r", step_id="s"
    )

    compiled = await _edited_on(_PART, realignment.option_ids, realignment)

    assert compiled == _Compiled(
        part=_PART, spec_id=_PART["dataset"]["id"], resolved_at=None, answer={"parts": [_PART]}
    )
    assert requests == []


class _Describe:
    """data-mcp's `resolve_definition` describing a dataset as `_PART`, each call recorded."""

    def __init__(self) -> None:
        self.posted: list[dict[str, Any]] = []

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        del on_progress
        assert op == "resolve_definition"
        self.posted.append(dict(arguments))
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [_PART]}})


async def test_a_source_of_the_resolve_route_is_described_before_its_edit_is_posted(
    requests: list[httpx2.Request],
) -> None:
    old = "spec_" + "0" * 32
    reading = SearchReading(text="ODA", status="definite", spec_id=old)
    surface = _Describe()

    target = await _described(
        _EditTarget(pin=old, reading=reading, dataset=old),
        surface,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        label="all providers",
    )
    edited = await _edited(
        target, state={}, axis="flow_scope", option_id="flow_scope:inclusive", label="all providers"
    )

    assert surface.posted == [{"spec_id": old}]
    option = part_alternatives(_PART).option("flow_scope:inclusive")
    assert option is not None
    (post, _) = [r for r in requests if r.method == "POST"]
    assert json.loads(post.content) == option.edit
    assert edited.target.pin == old
