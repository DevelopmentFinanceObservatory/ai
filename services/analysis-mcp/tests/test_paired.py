"""`compare` and `sum_of` with `on`, paired member by member, against dfo-apis' runner.

The runner's answers are replayed from `fixtures/runner_replies.json`, recorded by
dfo-apis' own runner over the frames these tests seed (`runner_replay`), so each
call here sends the tree dfo-apis computed a paired result from, and each digest
renders the result dfo-apis gave. The frames are `paired_frames`'.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterator

import pytest
from analysis_mcp import verbs
from analysis_mcp.summary import LIST_CAP
from common.materialisation import (
    FrameRef,
    InMemoryMaterialisationStore,
    MaterialisationTrace,
    set_store,
)
from dfo_frame_grammar import Frame
from fastmcp.tools import ToolResult
from mcp.types import TextContent
from paired_frames import AID, FEW, GDP, MANY, ON, PLACE, RECIPIENT, Rows, frame
from runner_replay import ReplayedRunner, frame_digest


def _trace(ref: FrameRef) -> MaterialisationTrace:
    return MaterialisationTrace(
        upstream_trace={
            "graph_revision": "rev_test",
            "source_revisions": [{"source": "test", "revision": "1"}],
            "facets": [],
            "conversion": None,
        },
        spec_id=ref.spec_id,
        content_version=ref.content_version,
    )


@pytest.fixture
def store() -> Iterator[InMemoryMaterialisationStore]:
    held = InMemoryMaterialisationStore()
    set_store(held)
    yield held
    set_store(None)


async def _seed(store: InMemoryMaterialisationStore, seeded: Frame) -> dict[str, str]:
    digest = frame_digest(seeded)
    ref = FrameRef(spec_id=f"spec_{digest}", content_version=f"cv_{digest}")
    await store.put(ref, frame=seeded, trace=_trace(ref), writer="test")
    return ref.model_dump()


async def _frames(
    store: InMemoryMaterialisationStore, rows: tuple[Rows, Rows]
) -> tuple[dict[str, str], dict[str, str]]:
    aid_rows, gdp_rows = rows
    aid = await _seed(store, frame(AID, RECIPIENT, aid_rows))
    gdp = await _seed(store, frame(GDP, PLACE, gdp_rows))
    return aid, gdp


def _text(result: ToolResult) -> str:
    assert result.is_error is False, result.content
    (content,) = result.content
    assert isinstance(content, TextContent)
    return content.text


async def test_a_paired_sum_sends_on_from_its_frame_ref_side_and_digests_each_member(
    store: InMemoryMaterialisationStore, runner: ReplayedRunner
) -> None:
    aid, gdp = await _frames(store, FEW)

    result = await verbs.sum_of(frame_ref=aid, right_frame_ref=gdp, on=ON)

    (sent,) = runner.requests
    assert (sent["tree"]["verb"], sent["tree"]["arguments"]["on"]) == ("sum_of", ON)
    assert sent["tree"]["inputs"]["data"]["spec_id"] == aid["spec_id"]
    text = _text(result)
    assert "financingRecipient=country/ETH [2 period(s)]:\n  2021: 4 + 100 = 104\n" in text
    assert (
        "members left out: 1 of the left side with no partner (financingRecipient=country/GHA); "
        "1 of the right side with no partner (observationAbout=country/NGA); "
        "1 paired but sharing no period (financingRecipient=country/KEN)"
    ) in text
    assert "pairs left out: only the right reports financingRecipient=country/ETH 2023 (1)" in text
    # The left-out lines name every member the exclusions record, so no block repeats them.
    assert "exclusions" not in text
    assert result.structured_content is not None
    content = result.structured_content
    assert (content["dropped_key_count"], content["right_dropped_key_count"]) == (2, 2)


async def test_a_paired_compare_sends_on_from_its_right_side(
    store: InMemoryMaterialisationStore, runner: ReplayedRunner
) -> None:
    aid, gdp = await _frames(store, FEW)

    result = await verbs.compare(frame_ref=gdp, right_frame_ref=aid, on=ON)

    (sent,) = runner.requests
    assert (sent["tree"]["verb"], sent["tree"]["arguments"]["on"]) == ("compare", ON)
    assert sent["tree"]["inputs"]["data"]["spec_id"] == aid["spec_id"]
    text = _text(result)
    assert "financingRecipient=country/ETH [2 period(s)]:\n  2021: 100 -> 4 (delta -96)\n" in text
    assert "pairs left out: only the left reports financingRecipient=country/ETH 2023 (1)" in text


@pytest.mark.parametrize(
    "call",
    [
        lambda aid, gdp: verbs.sum_of(frame_ref=aid, right_frame_ref=gdp, on=ON),
        lambda aid, gdp: verbs.compare(frame_ref=gdp, right_frame_ref=aid, on=ON),
    ],
    ids=["sum_of", "compare"],
)
async def test_a_paired_digest_caps_its_members_and_counts_the_rest(
    store: InMemoryMaterialisationStore, call: Callable[..., Awaitable[ToolResult]]
) -> None:
    aid, gdp = await _frames(store, MANY)

    text = _text(await call(aid, gdp))

    assert text.startswith("sum_of: 30 paired member(s)") or text.startswith(
        "compare: 30 paired member(s)"
    )
    assert text.count(" [2 period(s)]:") == LIST_CAP
    assert text.count("(7 total)") == 2


async def test_compares_sum_form_turns_on_to_send_the_paired_sum(
    store: InMemoryMaterialisationStore, runner: ReplayedRunner
) -> None:
    aid, gdp = await _frames(store, FEW)

    await verbs.sum_of(frame_ref=aid, right_frame_ref=gdp, on=ON)
    # The compare tool's `on` runs from its right side under either operation.
    await verbs.compare(frame_ref=aid, right_frame_ref=gdp, operation="sum", on={PLACE: RECIPIENT})

    summed, compared = runner.requests
    assert compared == summed
