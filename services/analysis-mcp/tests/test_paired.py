"""`compare` and `sum_of` with `on`, paired member by member, against dfo-apis' runner.

The runner's answers are replayed from `fixtures/runner_replies.json`, recorded by
dfo-apis' own runner over the frames these tests seed (`runner_replay`), so each
call here sends the tree dfo-apis computed a paired result from, and each digest
renders the result dfo-apis gave. The frames are `paired_frames`'.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

import pytest
from analysis_mcp import verbs
from analysis_mcp.digest import _sum_label
from analysis_mcp.op_spec import compare_on, tool_arguments
from analysis_mcp.summary import LIST_CAP, Bounded, PairedFacts, VerbSummary
from common.materialisation import (
    FrameRef,
    InMemoryMaterialisationStore,
    MaterialisationTrace,
    set_store,
)
from dfo_frame_grammar import Frame
from digest_corpus import CEILING
from fastmcp.tools import ToolResult
from mcp.types import TextContent
from paired_frames import (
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
    frame,
    recorded_summary,
)
from pydantic import ValidationError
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
    assert text.startswith(
        "sum_of: 2 paired member(s), 2 (member, period) cell(s) both sides report"
    )
    assert "financingRecipient=country/ETH:\n  2021: 4 + 100 = 104\n" in text
    assert (
        "members left out: 1 of the left side with no partner (financingRecipient=country/GHA); "
        "1 of the right side with no partner (observationAbout=country/NGA); "
        "1 paired but sharing no period (financingRecipient=country/KEN)"
    ) in text
    # GDP is the right side, so its one-sided pair is named under its own column.
    assert "pairs left out: only the right reports observationAbout=country/ETH 2023 (1)" in text
    # The left-out lines name every member the exclusions record, so no block repeats them.
    assert "exclusions" not in text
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
    assert text.startswith(
        "compare: 2 paired member(s), 2 (member, period) cell(s) both sides report"
    )
    assert "financingRecipient=country/ETH:\n  2021: 100 -> 4 (delta -96)\n" in text
    assert "pairs left out: only the left reports observationAbout=country/ETH 2023 (1)" in text


@pytest.mark.parametrize(
    ("call", "label"),
    [
        (
            verbs.compare,
            f"{AID}, {UK} minus {US}, member by member",
        ),
        (
            verbs.sum_of,
            f"sum of {AID}, {US} and {UK}, member by member",
        ),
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

    assert re.search(rf"\nstat_var \S+: {re.escape(label)}\n", text), text
    assert "financingRecipient=country/ETH:\n" in text


_CUT = Bounded(shown=tuple(f"{AID}{at}" for at in range(LIST_CAP)), count=25, cap=LIST_CAP)


@pytest.mark.parametrize(
    ("side", "label"),
    [
        (Bounded(shown=(AID,), count=1, cap=LIST_CAP), f"sum of {AID}"),
        (_CUT, f"sum of {AID}0 and 24 more and {AID}0 and 24 more"),
    ],
    ids=["whole", "cut"],
)
def test_a_paired_sum_of_one_variable_with_no_entity_differing_reads_as_a_sum_of_it(
    side: Bounded[str], label: str
) -> None:
    """Two sides of one StatVar with no entity column differing give the label
    `_difference_label` gives a difference, with no "and" between equal sides. Two cut
    sides read as differing whatever they show, since the rule states nothing of what
    a cut list leaves out."""
    result = PairedFacts.model_construct(
        left_stat_vars=side, right_stat_vars=side, left_entities={}, right_entities={}
    )

    assert _sum_label(result) == label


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
async def test_a_paired_digest_shows_one_budget_of_cells_and_counts_the_rest(
    store: InMemoryMaterialisationStore,
    verb: str,
    call: Callable[..., Awaitable[ToolResult]],
    rows: tuple[Rows, Rows],
    members: int,
    cells: int,
) -> None:
    aid, gdp = await _frames(store, rows)

    text = _text(await call(aid, gdp))

    assert text.startswith(
        f"{verb}: {members} paired member(s), {cells} (member, period) cell(s) both sides report\n"
    )
    shown = [line for line in text.split("\n") if re.match(r"  \d{4}: ", line)]
    assert len(shown) == LIST_CAP
    assert f"... {cells - LIST_CAP} more cell(s) not shown" in text
    assert len(text) <= CEILING


@pytest.mark.parametrize(
    "call",
    [
        lambda aid, gdp, on: verbs.compare(frame_ref=aid, right_frame_ref=gdp, on=on),
        lambda aid, gdp, on: verbs.compare(
            frame_ref=aid, right_frame_ref=gdp, operation="sum", on=on
        ),
        lambda aid, gdp, on: verbs.sum_of(frame_ref=aid, right_frame_ref=gdp, on=on),
    ],
    ids=["compare-difference", "compare-sum", "sum_of"],
)
async def test_two_left_columns_paired_with_one_right_column_refuse_by_the_tools_sides(
    store: InMemoryMaterialisationStore,
    runner: ReplayedRunner,
    call: Callable[..., Awaitable[ToolResult]],
) -> None:
    aid, gdp = await _frames(store, FEW)

    result = await call(aid, gdp, {RECIPIENT: PLACE, "donor": PLACE})

    assert result.is_error is True
    assert result.structured_content is not None
    assert result.structured_content["code"] == "op_spec_invalid"
    # The refusal names `on` as the field at fault, as dfo-apis' own does, and the
    # left side as the one holding the two columns.
    detail = result.structured_content["fix"]["detail"]
    assert detail.startswith("on: ")
    assert detail.index("left-side") < detail.index("right-side")
    assert runner.requests == []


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
    parameters as the arguments (`harness.recipe_replay`), `tool_arguments`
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
    assert first["tree"]["arguments"]["on"] == (compare_on(on) if verb == "compare" else on)
    assert again == first


def test_a_paired_summary_reads_only_the_cells_its_digest_shows() -> None:
    summary = VerbSummary.parse(recorded_summary("compare", members=40))

    result = summary.result
    assert isinstance(result, PairedFacts)
    assert (len(result.cells.shown), result.cells.count, result.member_count) == (LIST_CAP, 480, 40)
    # The largest cells by magnitude, in the order the runner listed them.
    every = recorded_summary("compare", members=40)["result"]["cells"]
    largest = sorted(abs(cell["value"]) for cell in every)[-LIST_CAP:]
    assert sorted(abs(cell.value) for cell in result.cells.shown) == largest
    listed = [(repr(cell["key"]), cell["time_period"]) for cell in every]
    positions = [
        listed.index((repr([list(pair) for pair in cell.key]), cell.time_period))
        for cell in result.cells.shown
    ]
    assert positions == sorted(positions)


@pytest.mark.parametrize(
    ("change", "errors"),
    [
        pytest.param(
            lambda result: {k: v for k, v in result.items() if k != "cells"},
            [("missing", ("result", "cells")), ("missing", ("result", "member_count"))],
            id="no-cells",
        ),
        pytest.param(
            lambda result: {**result, "cells": "absent"},
            [("malformed_summary", ("result", "cells"))],
            id="cells-not-a-list",
        ),
        pytest.param(
            lambda result: {**result, "cells": [{"value": 1.0}]},
            [("malformed_summary", ("result", "cells", 0, "key"))],
            id="cell-without-key",
        ),
        pytest.param(
            lambda result: {**result, "cells": []},
            [("value_error", ("result",))],
            id="empty-cells",
        ),
        pytest.param(
            lambda result: {**result, "intersected_periods": []},
            [("value_error", ("result",))],
            id="no-shared-period",
        ),
    ],
)
def test_a_paired_result_with_no_cells_to_show_does_not_parse(
    change: Callable[[dict[str, Any]], dict[str, Any]],
    errors: list[tuple[str, tuple[str | int, ...]]],
) -> None:
    """dfo-apis refuses a pairing no member shares a period in, so a result
    holding no cell or no shared period is not one it gives."""
    summary = recorded_summary("compare", members=1)
    summary["result"] = change(summary["result"])

    with pytest.raises(ValidationError) as raised:
        VerbSummary.parse(summary)

    assert [(e["type"], e["loc"]) for e in raised.value.errors()] == errors
