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
from harness.agents.planner.reads.source_reads import _Compiled, _edited_on
from harness.agents.planner.submit.alignment.pins import Realignment
from harness.cards.records.text import SearchReading
from harness.graph.nodes.switch import SwitchFailedError, _edited, _EditTarget
from harness.plan.search.alternatives import (
    SETTLED_AXES_BLOCK_KEY,
    SWITCHED,
    part_alternatives,
)

_ANSWERS = Path(__file__).parents[2] / "fixtures" / "answers_v2"


def _answer(name: str) -> dict[str, Any]:
    return json.loads((_ANSWERS / f"{name}_response_json.json").read_text())


# A gross disbursements part offering the inclusive provider option, and the answer
# describing a dataset counted on it.
_BEFORE = _answer("answer-definite-fetch.exchanges_0")
_AFTER = _answer("choose-part-by-mention.exchanges_1")
_PART = _BEFORE["parts"][0]


@pytest.fixture
async def requests() -> AsyncIterator[list[httpx2.Request]]:
    """dfo-apis storing every edit as `_AFTER`'s dataset and describing it as `_AFTER`."""
    seen: list[httpx2.Request] = []
    stored = {"id": _AFTER["parts"][0]["dataset"]["id"], "kind": "base"}

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        if request.url.path == "/v2/datasets":
            return httpx2.Response(201, json=stored)
        return httpx2.Response(200, json=_AFTER)

    set_record_lookup(
        LiveApisClient(
            base_url="http://apis.test", transport=httpx2.MockTransport(handler), max_attempts=1
        )
    )
    yield seen
    await reset_record_lookup()


def _target() -> _EditTarget:
    reading = SearchReading(text="ODA", status="definite", spec_id=_PART["dataset"]["id"])
    return _EditTarget(pin=_PART["dataset"]["id"], reading=reading, part=_PART)


async def test_a_switch_posts_the_alternatives_edit_and_holds_the_described_part(
    requests: list[httpx2.Request],
) -> None:
    option = part_alternatives(_PART).option("provider:inclusive")
    assert option is not None

    edited = await _edited(_target(), axis="provider", option_id=option.id, label=option.label)

    post, describe = requests
    assert json.loads(post.content) == option.edit
    assert json.loads(describe.content) == {"base": edited.spec_id}
    assert edited.spec_id == _AFTER["parts"][0]["dataset"]["id"]
    block = edited.digest["spec_block"]
    assert block[SETTLED_AXES_BLOCK_KEY]["provider"] == SWITCHED
    assert block[SETTLED_AXES_BLOCK_KEY]["sector"] == "asked"
    assert edited.digest["part_digests"][0]["variable"] == "ODA"


async def test_a_switch_to_an_option_with_no_edit_posts_nothing(
    requests: list[httpx2.Request],
) -> None:
    with pytest.raises(SwitchFailedError) as raised:
        await _edited(_target(), axis="provider", option_id="provider:contributions", label="x")

    assert raised.value.code == "requested_option_unavailable"
    assert requests == []


async def test_an_alignment_compiles_its_input_through_the_options_edit(
    requests: list[httpx2.Request],
) -> None:
    realignment = Realignment(
        spec_id=_PART["dataset"]["id"],
        option_ids=("provider:inclusive",),
        requirement_id="r",
        step_id="s",
    )

    compiled = await _edited_on(_PART, realignment.option_ids, realignment)

    assert isinstance(compiled, _Compiled)
    option = part_alternatives(_PART).option("provider:inclusive")
    assert option is not None
    (post, _) = requests
    assert json.loads(post.content) == option.edit
    assert compiled.spec_id == _AFTER["parts"][0]["dataset"]["id"]
    assert compiled.answer == _AFTER
