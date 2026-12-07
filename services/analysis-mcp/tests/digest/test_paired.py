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
from analysis_mcp.digest.paired import _paired_label
from analysis_mcp.opspec.models import tool_arguments, turn_on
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
            f"difference in {AID}, {PROVIDER}={UK} minus {PROVIDER}={US}, member by member",
        ),
        (
            verbs.sum_of,
            f"sum of {AID}, {PROVIDER}={US} plus {PROVIDER}={UK}, member by member",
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


_GBR = {"donor": "dcid:GBR"}
_FRA = {"donor": "dcid:FRA"}
_GBR_KEN = {"donor": "dcid:GBR", "recipient": "dcid:KEN"}
_FRA_TZA = {"donor": "dcid:FRA", "recipient": "dcid:TZA"}


_MEMBER = {"member": "member"}


def _labels(result: PairedFacts) -> tuple[str, str]:
    """`result`'s compare and sum_of labels, paired by `_MEMBER`."""
    return (
        _paired_label(result, summed=False, on=_MEMBER),
        _paired_label(result, summed=True, on=_MEMBER),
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
_X3 = "3 StatVars (dcid:X0, dcid:X1 and dcid:X2)"
_EACH = "each cell pairs one StatVar from each side"
_NEVER = f"{_EACH}, never the same one"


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
            "difference in dcid:X0, donor=dcid:FRA minus donor=dcid:GBR",
            "sum of dcid:X0, donor=dcid:GBR plus donor=dcid:FRA",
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
            f"difference in each of {_X3}, donor=dcid:FRA minus donor=dcid:GBR",
            f"sum of each of {_X3}, donor=dcid:GBR plus donor=dcid:FRA",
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
            "difference in each of 250 StatVars (dcid:X0 and 249 more), "
            "donor=dcid:FRA minus donor=dcid:GBR",
            "sum of each of 250 StatVars (dcid:X0 and 249 more), donor=dcid:GBR plus donor=dcid:FRA",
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
            "difference in dcid:X0, (donor=dcid:FRA, recipient=dcid:TZA) minus "
            "(donor=dcid:GBR, recipient=dcid:KEN)",
            "sum of dcid:X0, (donor=dcid:GBR, recipient=dcid:KEN) plus "
            "(donor=dcid:FRA, recipient=dcid:TZA)",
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
            "difference in dcid:X0",
            "sum of dcid:X0",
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
            f"{_X3} (donor=dcid:FRA) minus {_X3} (donor=dcid:GBR); {_NEVER}",
            f"{_X3} (donor=dcid:GBR) plus {_X3} (donor=dcid:FRA); {_NEVER}",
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
            "dcid:Y0 (donor=dcid:FRA) minus dcid:X0 (donor=dcid:GBR)",
            "dcid:X0 (donor=dcid:GBR) plus dcid:Y0 (donor=dcid:FRA)",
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
            "dcid:Y0 minus dcid:X0",
            "dcid:X0 plus dcid:Y0",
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
            f"{_X3} (donor=dcid:FRA) minus {_X3} (donor=dcid:GBR); {_EACH}, the same one "
            "in 3 of 8 cells",
            f"{_X3} (donor=dcid:GBR) plus {_X3} (donor=dcid:FRA); {_EACH}, the same one "
            "in 3 of 8 cells",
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
            "dcid:X0 (donor=dcid:FRA) minus dcid:X0 (donor=dcid:GBR)",
            "dcid:X0 (donor=dcid:GBR) plus dcid:X0 (donor=dcid:FRA)",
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
            f"{_X3} (donor=dcid:FRA) minus {_X3} (donor=dcid:GBR); {_EACH}",
            f"{_X3} (donor=dcid:GBR) plus {_X3} (donor=dcid:FRA); {_EACH}",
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
            "difference in dcid:X0, (donor=dcid:FRA, not narrowed to one recipient) minus "
            "(donor=dcid:GBR, recipient=dcid:KEN)",
            "sum of dcid:X0, (donor=dcid:GBR, recipient=dcid:KEN) plus "
            "(donor=dcid:FRA, not narrowed to one recipient)",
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
            "dcid:Y0 (donor=dcid:FRA, not narrowed to one recipient) minus "
            "dcid:X0 (donor=dcid:GBR, recipient=dcid:KEN)",
            "dcid:X0 (donor=dcid:GBR, recipient=dcid:KEN) plus "
            "dcid:Y0 (donor=dcid:FRA, not narrowed to one recipient)",
            id="none-one-sided-column",
        ),
    ],
)
def test_a_paired_label_names_the_differing_entities_and_the_stat_vars_each_cell_pairs(
    result: PairedFacts, difference: str, summed: str
) -> None:
    """The label names each entity column on which the sides differ, one side alone
    holding it included, whatever the StatVars, and reads StatVar sameness from the
    engine's `same_stat_var_cell_count` alone: every cell, none (sides of equal
    StatVar lists paired crosswise included), or some. Named per side, the verb's
    operation joins the sides and no side reads as a sum over its StatVars. A result
    that does not state the count reads per side and never as a difference in one
    StatVar."""
    assert _labels(result) == (difference, summed)


@pytest.mark.parametrize(
    ("bodies", "label"),
    [
        pytest.param(
            lambda: donor_bodies("compare", {US: {"country/KEN": 6.0}, UK: _TWO_RECIPIENTS}),
            f"difference in {AID}, {PROVIDER}={UK} minus {PROVIDER}={US}",
            id="compare-one-recipient-on-one-side",
        ),
        pytest.param(
            lambda: donor_bodies("sum_of", {US: {"country/KEN": 6.0}, UK: _TWO_RECIPIENTS}),
            f"sum of {AID}, {PROVIDER}={US} plus {PROVIDER}={UK}",
            id="sum_of-one-recipient-on-one-side",
        ),
        pytest.param(
            lambda: paired_bodies("compare", _KENYA_ALONE),
            f"{AID} minus {GDP}",
            id="compare-one-member-a-side",
        ),
        pytest.param(
            lambda: paired_bodies("sum_of", _KENYA_ALONE),
            f"{AID} plus {GDP}",
            id="sum_of-one-member-a-side",
        ),
        pytest.param(
            lambda: _crossed_bodies("compare", on={RECIPIENT: PROVIDER}),
            f"difference in {AID}, ({PROVIDER}={US}) minus ({RECIPIENT}=country/KEN)",
            id="compare-crossed",
        ),
        pytest.param(
            lambda: _crossed_bodies("sum_of", on={PROVIDER: RECIPIENT}),
            f"sum of {AID}, ({RECIPIENT}=country/KEN) plus ({PROVIDER}={US})",
            id="sum_of-crossed",
        ),
        pytest.param(
            lambda: _one_side_narrowed_bodies("compare", on={RECIPIENT: PROVIDER}),
            f"difference in {AID}, ({RECIPIENT}=each member) minus ({RECIPIENT}=country/KEN)",
            id="compare-key-alone",
        ),
        pytest.param(
            lambda: _one_side_narrowed_bodies("sum_of", on={PROVIDER: RECIPIENT}),
            f"sum of {AID}, ({RECIPIENT}=country/KEN) plus ({RECIPIENT}=each member)",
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

    assert f": {label}, member by member\n" in digest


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
    assert all("donor=dcid:FRA" in text and "donor=dcid:GBR" in text for text in labels.values())
    # One digit more on each side's count and on each "more" count.
    assert len(labels[250]) - len(labels[25]) == (2 if same else 4)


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
    summary, _ = paired_bodies("compare", FEW)
    summary["result"] = change(summary["result"])

    with pytest.raises(ValidationError) as raised:
        VerbSummary.parse(summary)

    assert [(e["type"], e["loc"]) for e in raised.value.errors()] == errors
