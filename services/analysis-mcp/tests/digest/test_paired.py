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
from analysis_mcp.digest.header import render_summary_digest
from analysis_mcp.digest.paired import _paired_names
from analysis_mcp.opspec.models import AggregateOpSpec, tool_arguments, turn_on
from analysis_mcp.runner import verbs
from analysis_mcp.summary.checks import VerbSummary
from analysis_mcp.summary.models import Bounded, PairedFacts
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from dfo_client_contract.analysis_summary import LIST_CAP
from dfo_frame_grammar import Frame
from fastmcp.tools import ToolResult
from mcp.types import TextContent
from pydantic import ValidationError

from ..support.digest_corpus import CEILING
from ..support.engine_summaries import bodies as engine_bodies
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
    donor_bodies,
    donors,
    flows,
    frame,
    paired_bodies,
)
from ..support.runner_replay import ReplayedRunner, frame_digest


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


_GBR = {"donor": "dcid:GBR"}
_FRA = {"donor": "dcid:FRA"}
_GBR_KEN = {"donor": "dcid:GBR", "recipient": "dcid:KEN"}
_FRA_TZA = {"donor": "dcid:FRA", "recipient": "dcid:TZA"}


_MEMBER = {"member": "member"}


def _labels(result: PairedFacts) -> tuple[str, str]:
    """`result`'s compare and sum_of labels, paired by `_MEMBER`."""
    return (
        _paired_names(result, summed=False, on=_MEMBER).label,
        _paired_names(result, summed=True, on=_MEMBER).label,
    )


def _stat_vars(count: int, prefix: str = "X") -> Bounded[str]:
    """A side measuring `count` StatVars, the first `LIST_CAP` shown."""
    names = tuple(f"dcid:{prefix}{at}" for at in range(min(count, LIST_CAP)))
    return Bounded(shown=names, count=count, cap=LIST_CAP)


def _paired(
    *,
    left: Bounded[str],
    right: Bounded[str],
    same: int | None,
    left_entities: dict[str, str],
    right_entities: dict[str, str],
) -> PairedFacts:
    """A paired result of 8 cells, `same` of which pair one StatVar with itself, keyed
    by `_MEMBER` on both sides."""
    return PairedFacts.model_construct(
        data_side="right",
        left_stat_vars=left,
        right_stat_vars=right,
        same_stat_var_cell_count=same,
        cells=Bounded(shown=(), count=8, cap=LIST_CAP),
        left_entities=left_entities,
        right_entities=right_entities,
    )


_TWO_RECIPIENTS = {"country/ETH": 4.0, "country/KEN": 3.0}

# The United States' aid to two members, and each member's aid to Kenya.
_CROSSED_FLOWS = (
    (US, "country/DEU", 1.0),
    (US, "country/FRA", 2.0),
    ("country/DEU", "country/KEN", 3.0),
    ("country/FRA", "country/KEN", 4.0),
)


def _crossed_bodies(verb: str, *, on: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The pinned engine's summaries of `verb` over `_CROSSED_FLOWS`, the side keyed by
    recipient narrowed to the United States as provider and the side keyed by provider
    to Kenya as recipient. `on` is the op-spec's, the data side's column first: the
    right side's for a `compare`, the left side's for a `sum_of`."""
    return engine_bodies(
        verb,
        {"frame_ref": flows(_CROSSED_FLOWS)},
        {"on": on, "left_entity": {RECIPIENT: "country/KEN"}, "right_entity": {PROVIDER: US}},
    )


# The United States' aid to two members, and one of them's aid to Kenya: a member
# of each side once in each year.
_CHAINED_FLOWS = (
    (US, "country/DEU", 1.0),
    (US, "country/FRA", 2.0),
    ("country/DEU", "country/KEN", 3.0),
)


def _one_side_narrowed_bodies(
    verb: str, *, on: dict[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The pinned engine's summaries of `verb` over `_CHAINED_FLOWS`, the side keyed by
    provider narrowed to Kenya as recipient and the side keyed by recipient not
    narrowed at all."""
    return engine_bodies(
        verb,
        {"frame_ref": flows(_CHAINED_FLOWS)},
        {"on": on, "left_entity": {RECIPIENT: "country/KEN"}},
    )


_KENYA_ALONE: tuple[Rows, Rows] = ({"country/KEN": {"2021": 4.0}}, {"country/KEN": {"2021": 100.0}})
_X3 = "X0, X1, and X2"


@pytest.mark.parametrize(
    ("result", "difference", "summed"),
    [
        pytest.param(
            _paired(
                left=_stat_vars(1),
                right=_stat_vars(1),
                same=8,
                left_entities=_GBR,
                right_entities=_FRA,
            ),
            "dcid:FRA minus dcid:GBR (right minus left)",
            "dcid:GBR plus dcid:FRA",
            id="all-1",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(3),
                right=_stat_vars(3),
                same=8,
                left_entities=_GBR,
                right_entities=_FRA,
            ),
            "dcid:FRA minus dcid:GBR (right minus left)",
            "dcid:GBR plus dcid:FRA",
            id="all-3",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(250),
                right=_stat_vars(250),
                same=8,
                left_entities=_GBR,
                right_entities=_FRA,
            ),
            "dcid:FRA minus dcid:GBR (right minus left)",
            "dcid:GBR plus dcid:FRA",
            id="all-250",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(1),
                right=_stat_vars(1),
                same=8,
                left_entities=_GBR_KEN,
                right_entities=_FRA_TZA,
            ),
            "dcid:FRA, dcid:TZA minus dcid:GBR, dcid:KEN (right minus left)",
            "dcid:GBR, dcid:KEN plus dcid:FRA, dcid:TZA",
            id="all-two-columns",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(1),
                right=_stat_vars(1),
                same=8,
                left_entities=_GBR,
                right_entities=_GBR,
            ),
            "Right minus left",
            "Left plus right",
            id="all-no-entity-differing",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(3),
                right=_stat_vars(3),
                same=0,
                left_entities=_GBR,
                right_entities=_FRA,
            ),
            f"{_X3} (dcid:FRA) minus {_X3} (dcid:GBR) (right minus left)",
            f"{_X3} (dcid:GBR) plus {_X3} (dcid:FRA)",
            id="crossed",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(1),
                right=_stat_vars(1, "Y"),
                same=0,
                left_entities=_GBR,
                right_entities=_FRA,
            ),
            "Y0 (dcid:FRA) minus X0 (dcid:GBR) (right minus left)",
            "X0 (dcid:GBR) plus Y0 (dcid:FRA)",
            id="none",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(1),
                right=_stat_vars(1, "Y"),
                same=0,
                left_entities={},
                right_entities={},
            ),
            "Y0 minus X0 (right minus left)",
            "X0 plus Y0",
            id="none-no-entity-differing",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(3),
                right=_stat_vars(3),
                same=3,
                left_entities=_GBR,
                right_entities=_FRA,
            ),
            f"{_X3} (dcid:FRA) minus {_X3} (dcid:GBR) (right minus left)",
            f"{_X3} (dcid:GBR) plus {_X3} (dcid:FRA)",
            id="some",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(1),
                right=_stat_vars(1),
                same=None,
                left_entities=_GBR,
                right_entities=_FRA,
            ),
            "X0 (dcid:FRA) minus X0 (dcid:GBR) (right minus left)",
            "X0 (dcid:GBR) plus X0 (dcid:FRA)",
            id="unstated",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(3),
                right=_stat_vars(3),
                same=None,
                left_entities=_GBR,
                right_entities=_FRA,
            ),
            f"{_X3} (dcid:FRA) minus {_X3} (dcid:GBR) (right minus left)",
            f"{_X3} (dcid:GBR) plus {_X3} (dcid:FRA)",
            id="unstated-3",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(1),
                right=_stat_vars(1),
                same=8,
                left_entities=_GBR_KEN,
                right_entities=_FRA,
            ),
            "dcid:FRA, all recipients minus dcid:GBR, dcid:KEN (right minus left)",
            "dcid:GBR, dcid:KEN plus dcid:FRA, all recipients",
            id="all-one-sided-column",
        ),
        pytest.param(
            _paired(
                left=_stat_vars(1),
                right=_stat_vars(1, "Y"),
                same=0,
                left_entities=_GBR_KEN,
                right_entities=_FRA,
            ),
            "Y0 (dcid:FRA, all recipients) minus X0 (dcid:GBR, dcid:KEN) (right minus left)",
            "X0 (dcid:GBR, dcid:KEN) plus Y0 (dcid:FRA, all recipients)",
            id="none-one-sided-column",
        ),
    ],
)
def test_a_paired_label_names_the_differing_entities_and_the_stat_vars_each_cell_pairs(
    result: PairedFacts, difference: str, summed: str
) -> None:
    """The label names each side by the entity cells on which the sides differ, one
    side alone holding a column included, and reads StatVar sameness from the engine's
    `same_stat_var_cell_count` alone: when every cell pairs one StatVar with itself no
    StatVar is named; when none or some do (sides of equal StatVar lists paired
    crosswise included), or the result does not say, each side names its StatVars."""
    assert _labels(result) == (difference, summed)


@pytest.mark.parametrize(
    ("bodies", "label"),
    [
        pytest.param(
            lambda: donor_bodies("compare", {US: {"country/KEN": 6.0}, UK: _TWO_RECIPIENTS}),
            f"{UK} minus {US} (right minus left), recipient by recipient",
            id="compare-one-recipient-on-one-side",
        ),
        pytest.param(
            lambda: donor_bodies("sum_of", {US: {"country/KEN": 6.0}, UK: _TWO_RECIPIENTS}),
            f"{US} plus {UK}, recipient by recipient",
            id="sum_of-one-recipient-on-one-side",
        ),
        pytest.param(
            lambda: paired_bodies("compare", _KENYA_ALONE),
            f"{AID.removeprefix('dcid:')} minus {GDP.removeprefix('dcid:')} (right minus left), "
            "recipient by recipient",
            id="compare-one-member-a-side",
        ),
        pytest.param(
            lambda: paired_bodies("sum_of", _KENYA_ALONE),
            f"{AID.removeprefix('dcid:')} plus {GDP.removeprefix('dcid:')}, recipient by recipient",
            id="sum_of-one-member-a-side",
        ),
        pytest.param(
            lambda: _crossed_bodies("compare", on={RECIPIENT: PROVIDER}),
            f"{US} minus country/KEN (right minus left), recipient by recipient",
            id="compare-crossed",
        ),
        pytest.param(
            lambda: _crossed_bodies("sum_of", on={PROVIDER: RECIPIENT}),
            f"country/KEN plus {US}, provider by provider",
            id="sum_of-crossed",
        ),
        pytest.param(
            lambda: _one_side_narrowed_bodies("compare", on={RECIPIENT: PROVIDER}),
            "each recipient minus country/KEN (right minus left), recipient by recipient",
            id="compare-key-alone",
        ),
        pytest.param(
            lambda: _one_side_narrowed_bodies("sum_of", on={PROVIDER: RECIPIENT}),
            "country/KEN plus each recipient, provider by provider",
            id="sum_of-key-alone",
        ),
    ],
)
def test_a_paired_label_never_names_a_key_column(
    bodies: Callable[[], tuple[dict[str, Any], dict[str, Any]]], label: str
) -> None:
    """A side's key column varies from member to member by design, so the label leaves
    it out of that side however its slice holds it: the United States giving to Kenya
    alone against the United Kingdom giving to Ethiopia and Kenya names the donors, and
    one member a side names neither key. A pairing that crosses the columns keeps each
    side's narrowing of the other side's key: each member's aid to Kenya against the
    United States' aid to that member names both Kenya and the United States. A side
    left with only its own key to name states that column as each member."""
    _, bounded = bodies()
    digest = render_summary_digest(VerbSummary.parse(bounded))

    assert digest.startswith(f"{label}, ")


@pytest.mark.parametrize("same", [8, 0], ids=["all", "none"])
def test_a_paired_label_names_both_donors_and_grows_by_digits_alone_past_five_stat_vars(
    same: int,
) -> None:
    def label(count: int) -> str:
        return _labels(
            _paired(
                left=_stat_vars(count),
                right=_stat_vars(count),
                same=same,
                left_entities=_GBR,
                right_entities=_FRA,
            )
        )[0]

    labels = {count: label(count) for count in (1, 3, 25, 250)}
    assert all("dcid:FRA" in text and "dcid:GBR" in text for text in labels.values())
    # Past five StatVars each side counts them, so 250 adds one digit a side over 25; a
    # pairing of every cell with itself names none.
    assert len(labels[250]) - len(labels[25]) == (0 if same else 2)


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
    parameters as the arguments (`harness.cards.rolling.recipe_replay`), `tool_arguments`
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


def test_a_paired_summary_reads_only_the_cells_its_digest_shows() -> None:
    full, _ = paired_bodies("compare", WIDE)
    summary = VerbSummary.parse(full)

    result = summary.result
    assert isinstance(result, PairedFacts)
    assert (len(result.cells.shown), result.cells.count, result.member_count) == (LIST_CAP, 480, 40)
    # The largest cells by magnitude, in the order the runner listed them.
    every = full["result"]["cells"]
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
            lambda result: {
                **result,
                "cells": [{"time_period": "2021", "value": 1.0}],
            },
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
    summary, _ = paired_bodies("compare", FEW)
    summary["result"] = change(summary["result"])

    with pytest.raises(ValidationError) as raised:
        VerbSummary.parse(summary)

    assert [(e["type"], e["loc"]) for e in raised.value.errors()] == errors
