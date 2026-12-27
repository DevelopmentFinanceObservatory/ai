"""Rollback coverage for the analysis runner."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable

import pytest
from analysis_mcp.opspec.models import AggregateOpSpec, tool_arguments, turn_on
from analysis_mcp.runner import verbs
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from fastmcp.tools import ToolResult
from mcp.types import TextContent

from ..support.digest_corpus import CEILING
from ..support.paired_frames import (
    AID,
    FEW,
    FLOWS,
    GDP,
    MANY,
    ON,
    PLACE,
    PROVIDER,
    RECIPIENT,
    UK,
    US,
    WIDE,
    Rows,
    donors,
    flows,
)
from ..support.runner_replay import ReplayedRunner
from .test_paired import (
    _frames,
    _seed,
)
from .test_paired import (
    store as store,  # noqa: PLC0414 -- register the shared pytest fixture
)

_AID = AID.removeprefix("dcid:")


_GDP = GDP.removeprefix("dcid:")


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
    # The left-out lines name every member the exclusions record, so nothing follows
    # them but the pairing.
    assert text.splitlines() == [
        f"{_AID} plus {_GDP}, recipient by recipient, 2021 to 2022: 2 recipients paired.",
        "  country/ETH:",
        "    2021: US$104",
        "    2022: US$115",
        "Left out, on the left with no partner: country/GHA.",
        "Left out, on the right with no partner: country/NGA.",
        "Left out, paired but sharing no period: country/KEN.",
        "Only the right side has data for some periods of country/ETH (1 period).",
        "The two sides measure different things in every cell.",
    ]
    assert result.structured_content is not None
    content = result.structured_content
    assert (content["dropped_key_count"], content["right_dropped_key_count"]) == (2, 2)


async def test_a_paired_compare_sends_on_turned_to_run_from_its_right_side(
    store: InMemoryMaterialisationStore, runner: ReplayedRunner
) -> None:
    aid, gdp = await _frames(store, FEW)

    result = await verbs.compare(frame_ref=gdp, right_frame_ref=aid, on={PLACE: RECIPIENT})

    (sent,) = runner.requests
    assert (sent["tree"]["verb"], sent["tree"]["arguments"]["on"]) == ("compare", ON)
    assert sent["tree"]["inputs"]["data"]["spec_id"] == aid["spec_id"]
    text = _text(result)
    assert text.splitlines()[:4] == [
        f"{_AID} minus {_GDP} (right minus left), recipient by recipient, 2021 to 2022: "
        "2 recipients paired.",
        "  country/ETH:",
        "    2021: -US$96.0",
        "    2022: -US$105.0",
    ]
    assert "Only the left side has data for some periods of country/ETH (1 period)." in text


@pytest.mark.parametrize(
    ("call", "label"),
    [
        (verbs.compare, f"{UK} minus {US} (right minus left), recipient by recipient, "),
        (verbs.sum_of, f"{US} plus {UK}, recipient by recipient, "),
    ],
    ids=["compare", "sum_of"],
)
async def test_two_donors_of_one_frame_paired_by_recipient_are_named_in_the_label(
    store: InMemoryMaterialisationStore,
    call: Callable[..., Awaitable[ToolResult]],
    label: str,
) -> None:
    aid = await _seed(store, donors())

    text = _text(
        await call(
            frame_ref=aid,
            left_entity={PROVIDER: US},
            right_entity={PROVIDER: UK},
            on=[RECIPIENT],
        )
    )

    assert text.startswith(label)
    assert "\n  country/ETH:\n" in text


@pytest.mark.parametrize(
    ("verb", "call"),
    [
        ("sum_of", lambda aid, gdp: verbs.sum_of(frame_ref=aid, right_frame_ref=gdp, on=ON)),
        (
            "compare",
            lambda aid, gdp: verbs.compare(
                frame_ref=gdp, right_frame_ref=aid, on={PLACE: RECIPIENT}
            ),
        ),
    ],
    ids=["sum_of", "compare"],
)
@pytest.mark.parametrize(
    ("rows", "members", "cells"), [(MANY, 30, 60), (WIDE, 40, 480)], ids=["many", "wide"]
)
async def test_a_paired_digest_counts_its_cells_past_the_list_cap(
    store: InMemoryMaterialisationStore,
    verb: str,
    call: Callable[..., Awaitable[ToolResult]],
    rows: tuple[Rows, Rows],
    members: int,
    cells: int,
) -> None:
    aid, gdp = await _frames(store, rows)

    text = _text(await call(aid, gdp))

    nouns = ("sums", "plus") if verb == "sum_of" else ("differences", "minus")
    lines = text.splitlines()
    assert lines[0].endswith(f": {members} recipients paired.")
    assert f" {nouns[1]} " in lines[0]
    # Too many cells to print, so they are counted by what they vary by.
    assert not any(re.match(r" +\d{4}: ", line) for line in lines)
    assert lines[1].startswith(f"{cells} {nouns[0]}, by recipient ({members}) and period (")
    assert len(text) <= CEILING


async def test_compares_sum_form_sends_the_paired_sum(
    store: InMemoryMaterialisationStore, runner: ReplayedRunner
) -> None:
    aid, gdp = await _frames(store, FEW)

    await verbs.sum_of(frame_ref=aid, right_frame_ref=gdp, on=ON)
    # The compare tool's `on` runs from its left side to its right, as sum_of's does.
    await verbs.compare(frame_ref=aid, right_frame_ref=gdp, operation="sum", on=ON)

    summed, compared = runner.requests
    assert compared == summed


@pytest.mark.parametrize(
    ("verb", "call", "on"),
    [
        ("compare", verbs.compare, {RECIPIENT: PROVIDER}),
        ("sum_of", verbs.sum_of, {PROVIDER: RECIPIENT}),
    ],
    ids=["compare", "sum_of"],
)
async def test_a_stored_pairing_replayed_through_its_tool_sends_the_same_tree(
    store: InMemoryMaterialisationStore,
    runner: ReplayedRunner,
    verb: str,
    call: Callable[..., Awaitable[ToolResult]],
    on: dict[str, str],
) -> None:
    """A stored recipe's op-spec is replayed through its tool with its stored
    parameters as the arguments, `tool_arguments`
    undoing the turn a `compare` call's `on` takes. Both frames carry both
    columns, so `on` turned the other way pairs them too, and only the tree sent
    shows a swap."""
    left, right = [await _seed(store, flows(rows)) for rows in FLOWS]
    sides = {"frame_ref": left, "right_frame_ref": right}

    _text(await call(**sides, on=on))
    (stored,) = runner.requests
    # The recipe keeps each input under its op-spec slot, which names the same frame.
    _text(await call(**sides, **tool_arguments(verb, stored["tree"]["arguments"])))

    first, again = runner.requests
    # Each tool's `on` runs left to right; compare's op-spec holds it turned.
    assert first["tree"]["arguments"]["on"] == (turn_on(on) if verb == "compare" else on)
    assert again == first


async def test_a_stored_sum_is_sent_again_without_the_coverage_apis_filled_in(
    store: InMemoryMaterialisationStore, runner: ReplayedRunner
) -> None:
    """dfo-apis refuses a request stating what a left-out name covers, which it writes
    into the stored op-spec, and an op-spec read from a recipe keeps it."""
    aid = await _seed(store, flows(FLOWS[0]))
    named = [{"column": PROVIDER, "values": ["groups/OECD.DAC"]}]
    covered = {
        "groups/OECD.DAC": {"refs": ["country/FRA"], "group": True, "unstated": ["NotApplicable"]}
    }
    parameters = {"aggregation": "sum", "group_by": ["time_period"]}
    stored = {**parameters, "leave_out": [{**named[0], "covered": covered}]}

    read = AggregateOpSpec.model_validate({"frame_ref": aid, **stored})
    await verbs.aggregate(frame_ref=aid, **tool_arguments("aggregate", stored))

    assert read.model_dump(mode="json")["leave_out"] == stored["leave_out"]
    (sent,) = runner.requests
    assert sent["tree"]["arguments"]["leave_out"] == named
