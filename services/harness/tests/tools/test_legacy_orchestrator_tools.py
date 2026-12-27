"""Coverage that exercises the rollback readers."""

from __future__ import annotations

import copy
import io
import json
import logging
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_mcp.runner import verbs
from analysis_mcp.runner.derived import DerivedUnread
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.service.settings import Readers
from data_mcp.settings import Settings as DataSettings
from data_mcp.settings import settings as data_settings
from data_mcp.upstream import holder as client_holder
from dfo_frame_grammar import Frame
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.cuts import CardRecord
from harness.cards.charts.facts import ChartIntent, ChartRefusal
from harness.cards.frames.legacy import derived as derived_frames
from harness.cards.frames.legacy.derived import DerivedFile
from harness.cards.frames.ranking import PlanRanking
from harness.cards.rolling.cards import RollingCards
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.tools import charts as charts_
from harness.tools.reference import CANNOT_DESCRIBE_DFO, DFO_FAQ_NOT_READ
from harness.turn.slots.frames import frame_id_for, register_frames
from harness.turn.slots.keys import (
    ORCHESTRATOR_FRAMES_KEY,
)

from ..support import drawn_cards
from ..support.cards.rolling_cards import one_reporter_ahead
from ..support.runner_frames import hold_root
from ..support.tools.orchestrator_tools import (
    REF,
    SPEC_LIFE,
    FakeExecutor,
)
from .test_orchestrator_tools import (
    _CATALOGUE_CASES,
    _CUT_CASES,
    _DERIVED_REF,
    _SEARCH_CATALOGUE_BODY,
    WIDE_STORE_REF,
    WIDE_VIEW,
    FakeSurface,
    FirstReadFails,
    HeldFrames,
    RowFrames,
    UnreachableSurface,
    WideFrameExecutor,
    _assert_a_chart_over_its_limit_ends_cut_or_refused,
    _assert_an_over_cap_rolling_chart_is_refused,
    _assert_every_cut_a_studio_refusal_offers_is_drawn,
    _assert_row_form_names,
    _catalogue_cases,
    _CatalogueClient,
    _check_row_forms,
    _figures,
    _intents,
    _one_chart,
    _stated,
    _tools,
    _wide_chart,
)

_ROW_FORM_CHECKED = frozenset(
    {
        "test_a_chart_over_its_limit_ends_cut_or_refused",
        "test_a_named_series_is_placed_by_the_rows_of_the_frame_the_card_draws",
        "test_make_charts_reads_a_derived_frame_once_a_call",
    }
)


@pytest.fixture(autouse=True)
def _passes_decide_as_their_row_forms(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    _check_row_forms(request.node.originalname, monkeypatch, _ROW_FORM_CHECKED)


def test_every_row_form_checked_name_is_a_test_of_this_module() -> None:
    _assert_row_form_names(_ROW_FORM_CHECKED, globals())


def _runner_file(rows: list[dict[str, Any]]) -> DerivedFile:
    """`rows` as dfo-apis' analysis runner serves a derived frame, a Parquet
    file whose `unit` column is text."""
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    return DerivedFile(data=buffer.getvalue(), num_rows=len(rows), rank_positions=False)


FOURTEEN_DONORS = {f"donor/{number:02d}": {"2024": float(number + 76)} for number in range(14)}


NAMED_STORE_REF = {"spec_id": "ops_" + "a" * 32, "content_version": "ocv_" + "a" * 32}


REPLAYED_REF = {"spec_id": "ops_" + "b" * 32, "content_version": "ocv_" + "b" * 32}


class ReplayingPlatform(FakeExecutor):
    """Draws every card on `REPLAYED_REF`, as a write the rolling-card rules
    moved to a replayed frame comes back: the revision's input frame is the
    replayed one, not the frame the intent named. The card is a bar chart of
    `FOURTEEN_DONORS`, whose platform summary states the coordinates of
    twelve."""

    def __init__(self) -> None:
        super().__init__()
        envelope = drawn_cards.chart("bar_chart", FOURTEEN_DONORS)
        envelope["provenance"]["inputs"] = [REPLAYED_REF]
        self.written = drawn_cards.write_reply(envelope, drawn_cards.stored(FOURTEEN_DONORS))

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        if tool == "get_data":
            fetched = await super().__call__(tool=tool, args=args, on_progress=on_progress)
            return {**fetched, "store_refs": [NAMED_STORE_REF]}
        return await super().__call__(tool=tool, args=args, on_progress=on_progress)


async def two_derived_files(ref: FrameRef) -> DerivedFile:
    """dfo-apis' derived files. The replayed frame holds `FOURTEEN_DONORS`, and
    the frame the intent named holds the same donors one value lower."""
    shift = {REPLAYED_REF["content_version"]: 0.0, NAMED_STORE_REF["content_version"]: 1.0}
    rows = [
        {
            **drawn_cards.coordinates(code),
            "time_period": period,
            "value": value - shift[ref.content_version],
        }
        for code, points in FOURTEEN_DONORS.items()
        for period, value in points.items()
    ]
    return _runner_file(rows)


async def test_a_named_series_is_placed_by_the_rows_of_the_frame_the_card_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A card the rolling-card rules moved to a replayed frame draws that
    frame's values, so a series the platform's summary states no coordinates
    for is placed by its rows, not by those of the frame the intent named."""
    monkeypatch.setattr(frame_rows, "derived_file", two_derived_files)
    tools, ctx = _tools(executor=ReplayingPlatform())
    await tools["fetch"](SPEC_LIFE, ctx)
    # The card's select names the donors it draws, as dfo-apis matches them
    # among the replayed frame's rows.
    chart = _one_chart(frame_id_for(REF))[0] | {
        "select_json": json.dumps({"observationAbout": list(FOURTEEN_DONORS)}),
        "state_values_for": ["donor/12"],
    }

    (card,) = (await tools["make_charts"]([chart], ctx))["charts"]

    assert "not_matched" not in card
    assert ("12", 88.0, "2024") in _figures(card)


async def _held_per_capita_sides(store: InMemoryMaterialisationStore) -> tuple[FrameRef, FrameRef]:
    """Aid to Kenya in US dollars and Kenya's population, 2020 to 2022, each held as
    `get_data` holds a fetched frame."""
    sides = []
    for spec, stat_var, unit, values in (
        (
            "d",
            "dcid:OfficialDevelopmentAssistanceNet_Disbursement",
            "dcid:USDollar",
            (100.0, 120.0, 150.0),
        ),
        ("e", "dcid:Count_Person", None, (50.0, 50.0, 60.0)),
    ):
        frame = Frame.build(
            role_keys=["observationAbout"],
            rows=[
                {
                    "stat_var": stat_var,
                    "observationAbout": "country/KEN",
                    "time_period": period,
                    "value": value,
                    "unit": unit,
                }
                for period, value in zip(("2020", "2021", "2022"), values, strict=True)
            ],
        )
        ref = FrameRef(spec_id="spec_" + spec * 32, content_version="cv_" + spec * 32)
        await hold_root(
            store,
            ref,
            frame=frame,
            trace=MaterialisationTrace(
                upstream_trace={"graph_revision": "rev_test", "facets": []},
                spec_id=ref.spec_id,
                content_version=ref.content_version,
            ),
        )
        sides.append(ref)
    return sides[0], sides[1]


async def test_make_charts_reads_a_derived_frame_once_a_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two cards on one quotient each read its rows for a covering select and a
    drawn period, and dfo-apis serves the file once for the whole call. A
    quotient's rows carry a composed unit, which dfo-apis serves as the JCS text
    of its object, so a quotient make_charts could not decode would be refused as
    unread; read, each empty select is written as one naming every series."""
    reads: list[Any] = []
    read_file = frame_rows.derived_file

    async def counting(ref: Any) -> Any:
        reads.append(ref)
        return await read_file(ref)

    monkeypatch.setattr(frame_rows, "derived_file", counting)
    store = InMemoryMaterialisationStore()
    set_store(store)
    try:
        aid, population = await _held_per_capita_sides(store)
        result = await verbs.quotient_of(
            frame_ref=aid.model_dump(), denominator_frame_ref=population.model_dump()
        )
        assert result.is_error is False, result.content[0].text
        quotient = {
            "spec_id": result.structured_content["spec_id"],
            "content_version": result.structured_content["content_version"],
        }
        series = f"dcid:{quotient['spec_id']}"
        view = {"dimensions": [{"name": "stat_var", "values": [series], "plural": False}]}
        executor = FakeExecutor()
        tools, ctx = _tools(executor=executor)
        register_frames(ctx.state, [(quotient, view, None)])

        drawn = await tools["make_charts"](
            [
                {
                    "frame": frame_id_for(quotient),
                    "type": chart_type,
                    "title": "Aid per person",
                    "select_json": "{}",
                }
                for chart_type in ("line_chart", "table")
            ],
            ctx,
        )
    finally:
        set_store(None)

    assert all("error" not in chart for chart in drawn["charts"]), drawn
    assert len(reads) == 1
    # The quotient sums each side per period, so its one series is its own stat_var.
    writes = [
        args["intent"]["select"] for tool, args in executor.calls if tool == "write_component"
    ]
    assert writes == [{"stat_var": series}] * 2


_THREE_DERIVED_ROWS = [
    {
        "stat_var": "dcid:x",
        "observationAbout": f"country/{code}",
        "time_period": "2024",
        "value": 1.0,
    }
    for code in ("KEN", "NGA", "GHA")
]


_UNDECODABLE_FILE = DerivedFile(data=b"not parquet", num_rows=3, rank_positions=False)


_CORRUPT_FOOTER = b"PAR1 not a footer"


@pytest.mark.parametrize(
    ("first", "later_fails", "errors", "reads", "recurs"),
    [
        pytest.param(TimeoutError("dfo-apis timeout"), False, 0, [None, 3, 3, 3], 2, id="timeout"),
        pytest.param(
            ConnectionError("dfo-apis unreachable"), False, 0, [None, 3, 3, 3], 2, id="transport"
        ),
        pytest.param(
            DerivedUnread(code="upstream_error", retryable=True, detail="503"),
            False,
            0,
            [None, 3, 3, 3],
            2,
            id="retryable",
        ),
        pytest.param(
            TimeoutError("dfo-apis timeout"), True, 0, [None] * 4, 2, id="timeout-persistent"
        ),
        pytest.param(
            DerivedUnread(code="upstream_error", retryable=True, detail="503"),
            True,
            0,
            [None] * 4,
            2,
            id="retryable-persistent",
        ),
        pytest.param(
            DerivedUnread(code="frame_not_held", retryable=False, detail="no such frame"),
            False,
            0,
            [None] * 4,
            1,
            id="not-retryable",
        ),
        pytest.param(_UNDECODABLE_FILE, False, 1, [None] * 4, 1, id="undecodable"),
        pytest.param(_CORRUPT_FOOTER, False, 1, [None] * 4, 1, id="corrupt-footer"),
    ],
)
async def test_a_failed_derived_read_is_asked_again_once_when_it_may_pass(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    first: Exception | DerivedFile | bytes,
    later_fails: bool,
    errors: int,
    reads: list[int | None],
    recurs: int,
) -> None:
    """Four passes of one make_charts call read a derived frame whose first
    read fails. A refusal dfo-apis marks not retryable, a file that does not
    decode and a file whose Parquet footer does not parse (read by
    `derived_file` itself) leave the frame unread for the call after one
    request, logged at error. A timeout, a transport error or a retryable
    refusal is asked once more: a second failure leaves the frame unread for
    the call, two requests in all, and a success charts it."""
    served: list[FrameRef] = []

    async def read_file(ref: FrameRef) -> bytes:
        served.append(ref)
        assert isinstance(first, bytes)
        return first

    async def derived(ref: FrameRef) -> DerivedFile:
        if isinstance(first, bytes):
            return await derived_frames.derived_file(ref)
        served.append(ref)
        if len(served) > 1 and not later_fails:
            return _runner_file(_THREE_DERIVED_ROWS)
        if isinstance(first, Exception):
            raise first
        return first

    async def manifest(_: FrameRef) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(frame_rows, "derived_file", derived)
    monkeypatch.setattr(derived_frames, "read_derived_manifest", manifest)
    monkeypatch.setattr(derived_frames, "read_derived_file", read_file)

    with (
        caplog.at_level(logging.ERROR, logger=frame_rows.logger.name),
        frame_rows.frame_reads_once(),
    ):
        read = [
            await frame_rows.frame_work(_DERIVED_REF, lambda held: held.frame.num_rows)
            for _ in range(4)
        ]

    assert read == reads
    assert len(served) == recurs
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == errors


class _WorkError(Exception):
    pass


@pytest.mark.parametrize("ref", [WIDE_STORE_REF, _DERIVED_REF], ids=["stored", "derived"])
async def test_a_failure_of_the_work_on_a_read_frame_propagates(
    monkeypatch: pytest.MonkeyPatch, ref: dict[str, str]
) -> None:
    """A stored or a derived frame read and decoded, whose work raises, raises
    that error to the pass. Only a failed read or decode answers None."""
    monkeypatch.setattr(frame_rows, "get_frame_store", FirstReadFails)

    async def derived(_: FrameRef) -> DerivedFile:
        return _runner_file(_THREE_DERIVED_ROWS)

    monkeypatch.setattr(frame_rows, "derived_file", derived)

    def work(_: Any) -> None:
        raise _WorkError

    with frame_rows.frame_reads_once(), pytest.raises(_WorkError):
        await frame_rows.frame_work(ref, work)


@pytest.mark.parametrize(
    ("carried", "computed"),
    [(True, False), (False, False), (True, True)],
    ids=["kinds", "no-kinds", "computed-member"],
)
async def test_a_cut_of_a_derived_frame_ranks_by_its_own_kind_cells(
    monkeypatch: pytest.MonkeyPatch, carried: bool, computed: bool
) -> None:
    """A line chart of twenty providers on a frame dfo-apis' analysis runner
    computed is cut from the derived file to the largest eight, ranked by the kind
    cells its rows carry, with no kinds read. Rows carrying none are not cut and read
    nothing, since the frame's roots were read without them. A member the analysis
    added, the largest, which the engine writes `untyped`, is of another kind and is
    left out of the cut."""
    members = [f"donor/{number:02d}" for number in range(20)] + (["donor/99"] if computed else [])
    rows = [
        {
            "stat_var": "dcid:aid",
            "financingProvider": member,
            "financingRecipient": "country/KEN",
            "time_period": period,
            "value": float(int(member[-2:]) if period == "2024" else 100 - int(member[-2:])),
            "unit": "USDollar",
        }
        | (
            {"financingProvider_party_kind": "untyped" if member == "donor/99" else "party"}
            if carried
            else {}
        )
        for member in members
        for period in ("2023", "2024")
    ]
    served = _runner_file(rows)
    reads: list[Any] = []
    kind_reads: list[Any] = []

    async def derived(ref: FrameRef) -> DerivedFile:
        reads.append(ref)
        return served

    member_cells = charts_._member_cells

    async def reading_kinds(*args: Any) -> Any:
        kind_reads.append(args[1])
        return await member_cells(*args)

    monkeypatch.setattr(frame_rows, "derived_file", derived)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: HeldFrames(providers=20))
    monkeypatch.setattr(charts_, "_member_cells", reading_kinds)
    executor = WideFrameExecutor(providers=20, view=copy.deepcopy(WIDE_VIEW))
    chart = charts_.Chart.model_validate(
        _wide_chart(type="line_chart") | {"frame": frame_id_for(_DERIVED_REF)}
    )
    frame_id = frame_id_for(_DERIVED_REF)
    state = {
        ORCHESTRATOR_FRAMES_KEY: {frame_id: {"ref": _DERIVED_REF, "view": copy.deepcopy(WIDE_VIEW)}}
    }
    frame = state[ORCHESTRATOR_FRAMES_KEY][frame_id]
    request = charts_._chart_request(chart, {"financingRecipient": "country/KEN"})

    with frame_rows.frame_reads_once():
        plan = await charts_._decided(chart, request, frame, state, executor)

    assert len(reads) == 1
    get_data = [args for tool, args in executor.calls if tool == "get_data"]
    assert (kind_reads, get_data) == ([], [])
    if not carried:
        assert isinstance(plan, ChartRefusal), plan
        return
    assert isinstance(plan, ChartIntent), plan
    assert plan.cut is not None
    assert plan.cut.other_kinds == (1 if computed else 0)
    assert plan.select.get("financingProvider") == [
        f"donor/{number:02d}" for number in range(19, 11, -1)
    ]


_RANKED_REF = {"spec_id": "spec_" + "e" * 32, "content_version": "cv_" + "e" * 32}


@pytest.mark.parametrize(
    ("providers", "titles"),
    [
        pytest.param(
            53,
            (
                "Change (24 lowest of 53 in 2024)",
                "Change (24 of 53 in 2024, ranked by another measure)",
                "Change (24 highest of 53 in 2024)",
            ),
            id="over-the-cap",
        ),
        pytest.param(10, ("Change, 2024",) * 3, id="under-the-cap"),
    ],
)
async def test_charts_of_a_ranked_frame_keep_and_order_its_members_by_the_ranking(
    monkeypatch: pytest.MonkeyPatch, providers: int, titles: tuple[str, str, str]
) -> None:
    """A plan ranks providers by the change of their aid, lowest first, and joins the
    percent change beside it. Provider 00 fell the most and has the highest percent
    change. A chart of either value keeps the members the ranking puts first and draws them
    lowest first; the one of the other value says another measure ranked them. A chart asked
    for largest first keeps the highest, and only its card records an order its user chose.
    A title copied from a cut card loses its cut."""
    members = [f"donor/{number:02d}" for number in range(providers)]
    change = {member: float(number - 15) for number, member in enumerate(members)}
    percent = {member: float(20 - number) for number, member in enumerate(members)}
    served = _runner_file(
        [
            {
                "stat_var": "dcid:aid",
                "financingProvider": member,
                "financingProvider_party_kind": "party",
                "time_period": "2024",
                "value": values[member],
                "unit": unit,
            }
            for unit, values in (("USDollar", change), ("Percent", percent))
            for member in members
        ]
    )
    plan = PlanRanking(
        column="provider",
        direction="ascending",
        ranked_column="provider",
        ranked_frame=FrameRef(**_RANKED_REF),
    )

    async def derived(_: FrameRef) -> DerivedFile:
        return served

    async def ranking(ref: FrameRef) -> PlanRanking:
        assert ref == FrameRef(**_DERIVED_REF)
        return plan

    store = RowFrames(
        {member: {"2024": value} for member, value in change.items()}, wide=_RANKED_REF
    )
    monkeypatch.setattr(frame_rows, "derived_file", derived)
    monkeypatch.setattr(frame_rows, "plan_ranking", ranking)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: store)
    view = {
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:aid"], "plural": False, "total_count": 1},
            {
                "name": "financingProvider",
                "values": members,
                "plural": True,
                "total_count": providers,
            },
            {"name": "unit", "values": ["USDollar", "Percent"], "plural": True, "total_count": 2},
        ],
        "period_grain": "year",
        "coverage": ["2024", "2024"],
    }
    executor = FakeExecutor()
    tools, ctx = _tools(executor=executor)
    register_frames(ctx.state, [(_DERIVED_REF, view, None)])
    chart = {"frame": frame_id_for(_DERIVED_REF), "type": "bar_chart", "title": "Change"}
    cut = providers > 24
    asked = [
        {"select_json": json.dumps({"unit": "USDollar"})},
        {
            "select_json": json.dumps({"unit": "Percent"}),
            "title": titles[0] if cut else "Change",
        },
        {"select_json": json.dumps({"unit": "USDollar"}), "order": "largest_first"},
    ]

    result = await tools["make_charts"]([chart | one for one in asked], ctx)

    lowest, other, largest = intents = _intents(executor)
    assert [intent["title"] for intent in intents] == list(titles), result
    directions = [intent["order"]["direction"] for intent in intents]
    assert directions == ["ascending", "ascending", "descending"]
    records = [
        CardRecord.from_json(card.get("record"))
        for card in ctx.state["orchestrator:drawn_cards"]["drawn"].values()
    ]
    assert [record.chosen_order for record in records] == [None, None, "descending"]
    stated = [record.title for record in records if record.title is not None]
    assert [title.text for title in stated] == (list(titles) if cut else [])
    assert {title.subject for title in stated} == ({"Change"} if cut else set())
    if not cut:
        return
    assert lowest["select"]["financingProvider"] == members[:24]
    assert other["select"]["financingProvider"] == members[:24]
    assert largest["select"]["financingProvider"] == members[:28:-1]
    notes = [one["note"] for one in result["charts"]]
    assert "24 lowest" in notes[0]
    assert "ranks another value than this card shows, lowest first" in notes[1]
    assert "24 highest" in notes[2]


@pytest.mark.parametrize(
    ("carried", "offered"), [(False, False), (True, True)], ids=["no-kinds", "kinds"]
)
async def test_every_cut_a_studio_refusal_offers_is_drawn(
    monkeypatch: pytest.MonkeyPatch, carried: bool, offered: bool
) -> None:
    await _assert_every_cut_a_studio_refusal_offers_is_drawn(
        monkeypatch, _DERIVED_REF, {}, carried, offered, _runner_file
    )


@pytest.mark.parametrize("case", [case for case, cell in _CUT_CASES.items() if cell.derived])
async def test_a_chart_over_its_limit_ends_cut_or_refused(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    await _assert_a_chart_over_its_limit_ends_cut_or_refused(monkeypatch, case, _runner_file)


async def test_a_chart_over_the_cap_on_a_rolling_frame_is_refused_and_nothing_is_cut(
    runner: Any,
) -> None:
    """A frame the rolling-card rules call rolling is described as rolling,
    so a select over the cap on it is not cut: its empty select names no
    series the view lists in full, and no write reaches those rules. They would refuse the title a cut writes, for
    naming the frame's latest period, and would admit a window of that period
    under a title that leaves it out."""
    async with one_reporter_ahead(runner) as scene:
        ref, recipe = await scene.rolling()
        await _assert_an_over_cap_rolling_chart_is_refused(
            RollingCards(native=False), ref, recipe["anchor"]["period"]
        )


@pytest.mark.parametrize(("client", "counts"), _catalogue_cases(), ids=_CATALOGUE_CASES)
async def test_explain_dfo_reads_dfo_faq_through_the_surface_and_the_counts_from_the_catalogue(
    client: _CatalogueClient, counts: str
):
    """dfo-faq comes through the bare surface: the recording one would put more
    steps beside `explain_dfo`'s own. The counts are read as library code from the
    search catalogue and call no tool. Counts that could not be read are named
    unavailable, never quoted."""
    data_settings.set(DataSettings(api_readers=Readers(native=False)))
    recorded = FakeSurface(ToolCallResult(is_error=False, text="unused"))
    bare = FakeSurface(ToolCallResult(is_error=False, text="# The DFO\nBuilt by ONE Data."))
    tools, _ = _tools(surface=recorded, dfo_faq_surface=bare)
    client_holder.set_client(client)  # ty: ignore[invalid-argument-type]
    try:
        explained = await tools["explain_dfo"]()
    finally:
        client_holder.set_client(None)

    assert bare.calls == [("get_skill", {"skill_id": "dfo-faq"})]
    assert recorded.calls == []
    assert client.requests == [("GET", "/api/search/catalogue")]
    assert explained == {"explainer": "# The DFO\nBuilt by ONE Data.", "counts": counts}


@pytest.fixture
def search_catalogue_client():
    """A search catalogue client installed as data-mcp's own for the test, so
    `explain_dfo` reads no network."""
    client = _CatalogueClient(_SEARCH_CATALOGUE_BODY)
    client_holder.set_client(client)  # ty: ignore[invalid-argument-type]
    yield client
    client_holder.set_client(None)


@pytest.mark.parametrize(
    ("surface", "said"),
    [
        (
            FakeSurface(
                ToolCallResult(is_error=True, structured_content={"code": "capability_unavailable"})
            ),
            CANNOT_DESCRIBE_DFO,
        ),
        (
            FakeSurface(
                ToolCallResult(is_error=True, structured_content={"code": "skill_not_found"})
            ),
            CANNOT_DESCRIBE_DFO,
        ),
        (
            FakeSurface(
                ToolCallResult(is_error=True, structured_content={"code": "service_unavailable"})
            ),
            DFO_FAQ_NOT_READ,
        ),
        (UnreachableSurface(ToolCallResult(is_error=False, text="")), DFO_FAQ_NOT_READ),
    ],
)
async def test_explain_dfo_says_plainly_when_dfo_faq_cannot_be_read(
    surface: FakeSurface, said: str, search_catalogue_client: _CatalogueClient
):
    data_settings.set(DataSettings(api_readers=Readers(native=False)))
    tools, _ = _tools(dfo_faq_surface=surface)

    answered = await tools["explain_dfo"]()

    assert answered["error"] == said
    assert _stated(answered) == (
        ("tool_not_configured", "do_not_retry")
        if said == CANNOT_DESCRIBE_DFO
        else ("transient_unavailable", "retry_after_delay")
    )
