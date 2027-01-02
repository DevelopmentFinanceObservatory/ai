"""The frame a call names, as dfo-apis' runner computes it: a bare `spec_id`, a frame
the runner lost, a frame beside one computed from it, and `place_level`. Each pair of calls here is one tree to the runner
under two spellings, so each asserts both get the same `ops_` ids, which dfo-apis
derives from the recipe's normal form.

The runner's answers are replayed from `fixtures/runner_replies.json`, recorded by
dfo-apis' own runner over the frames these tests seed (`runner_replay`).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from analysis_mcp.runner import verbs
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from dfo_frame_grammar import Frame
from fastmcp.tools import ToolResult

from ..support.party_frames import OFFICIAL, provider_frame
from ..support.runner_replay import ReplayedRunner, _held_root, frame_digest

_GDP = "dcid:Amount_EconomicActivity_GrossDomesticProduction_Nominal"
_PLACE_TYPE = "observationAbout_type"
# The mint options the public `get_data` fetches a place frame with.
_FETCHED = {"format": "parquet", "bundle": False, "layout": "frame", "columns": [_PLACE_TYPE]}

# GDP at the world and at three countries: places of several levels.
_PLACES = {
    "Earth": ("Place", 105.0),
    "country/USA": ("Country", 27.0),
    "country/CHN": ("Country", 18.0),
    "country/FIN": ("Country", 0.3),
}


def _gdp() -> Frame:
    return Frame.build(
        role_keys=["observationAbout", _PLACE_TYPE],
        rows=[
            {
                "stat_var": _GDP,
                "observationAbout": place,
                _PLACE_TYPE: types,
                "time_period": year,
                "value": value + (int(year) - 2022),
                "unit": "USDollar",
            }
            for place, (types, value) in _PLACES.items()
            for year in ("2022", "2023")
        ],
    )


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


class _RecordingStore(InMemoryMaterialisationStore):
    """The store, keeping each mint record put in it."""

    def __init__(self) -> None:
        super().__init__()
        self.mint_records: list[MintRecord] = []

    async def put_mint_record(self, record: MintRecord) -> None:
        self.mint_records.append(record)
        await super().put_mint_record(record)


@pytest.fixture
def store():
    held = _RecordingStore()
    set_store(held)
    yield held
    set_store(None)


async def _fetch(store: InMemoryMaterialisationStore, *, recorded: bool = True) -> dict[str, str]:
    """`_gdp` as the public `get_data` holds it: the dataset version apis serves, and the
    frame of its place-type column beside it under the pair the caller gets, named by
    a mint record. Unless `recorded`, the store has lost the frame and its record, as
    after a flush, and holds the dataset version alone for the runner to read."""
    frame = _gdp()
    digest = frame_digest(frame)
    dataset = FrameRef(spec_id=f"spec_{digest}", content_version=f"cv_{digest}")
    held = FrameRef(spec_id=dataset.spec_id, content_version=f"cv_{digest[::-1]}")
    await store.put(dataset, frame=frame, trace=_trace(dataset), writer="test")
    if recorded:
        await store.put(held, frame=frame, trace=_trace(held), writer="test")
        await store.put_mint_record(MintRecord(frame=held, dataset=dataset, options=_FETCHED))
    return held.model_dump()


async def test_recording_resolves_default_columns_before_selecting_a_mint(
    store: _RecordingStore,
) -> None:
    dataset = FrameRef(spec_id="spec_" + "1" * 32, content_version="cv_" + "2" * 32)
    sibling = FrameRef(spec_id=dataset.spec_id, content_version="cv_" + "3" * 32)
    typed = _gdp()
    table = typed.table.drop([_PLACE_TYPE])
    plain = Frame.from_table(columns=tuple(table.column_names), table=table)
    await store.put(dataset, frame=plain, trace=_trace(dataset), writer="test")
    await store.put_mint_record(MintRecord(frame=dataset, dataset=dataset, options={}))
    with pytest.raises(ValueError, match="Missing recorded rendering"):
        await _held_root(dataset, {})
    await store.put(sibling, frame=typed, trace=_trace(sibling), writer="test")
    await store.put_mint_record(MintRecord(frame=sibling, dataset=dataset, options=_FETCHED))
    assert await _held_root(dataset, {}) is typed
    assert await _held_root(dataset, {"columns": []}) is plain


def _ids(result: ToolResult) -> tuple[str, str]:
    assert result.is_error is False, result.content
    content = result.structured_content
    assert content is not None
    return content["spec_id"], content["content_version"]


_WINDOW = {"window_start": "2022", "window_end": "2023", "entity_by": ("observationAbout",)}


# A bare spec_id ----------------------------------------------------------------------


async def test_a_bare_spec_id_computes_what_the_frame_get_data_returns_computes(
    store: _RecordingStore, runner: ReplayedRunner
) -> None:
    fetched = await _fetch(store)

    after_get_data = await verbs.growth(frame_ref=fetched, **_WINDOW)
    bare = await verbs.growth(frame_ref={"spec_id": fetched["spec_id"]}, **_WINDOW)

    assert runner.requests[-1]["tree"]["inputs"]["data"] == {"spec_id": fetched["spec_id"]}
    assert _ids(bare) == _ids(after_get_data)
    # The digest names the frame the Spec was read as, which the store now records.
    read = store.mint_records[-1]
    assert isinstance(bare.content, list)
    assert read.frame.content_version in bare.content[0].text


async def test_the_pair_a_bare_call_names_reads_the_frame_that_call_read(
    store: _RecordingStore, runner: ReplayedRunner
) -> None:
    spec_id = (await _fetch(store, recorded=False))["spec_id"]
    by_place = {"aggregation": "sum", "group_by": ("observationAbout", "time_period")}

    await verbs.growth(frame_ref={"spec_id": spec_id}, **_WINDOW)
    (read,) = store.mint_records
    named = await verbs.aggregate(frame_ref=read.frame.model_dump(), **by_place)
    bare = await verbs.aggregate(frame_ref={"spec_id": spec_id}, **by_place)

    assert runner.requests[-2]["tree"]["inputs"]["data"] == {
        **read.dataset.model_dump(),
        "rendering": {"without_party_totals": False, "columns": ["observationAbout_type"]},
    }
    assert _ids(named) == _ids(bare)


async def test_a_frame_lost_with_its_mint_record_refuses_as_not_held(
    store: _RecordingStore, runner: ReplayedRunner
) -> None:
    """Neither the store nor dfo-apis names the frame, so no root rebuilds it."""
    lost = await _fetch(store, recorded=False)
    refused = await verbs.growth(frame_ref=lost, rebuild_lost_frames=True, **_WINDOW)

    assert refused.structured_content is not None
    assert refused.structured_content["code"] == "frame_not_held"
    assert [request["tree"]["inputs"]["data"] for request in runner.requests] == [
        {**lost, "rendering": {"without_party_totals": False, "columns": []}},
    ]


# A frame beside a frame computed from it ------------------------------------------------

# The mint options `get_data` fetches a flow frame with: its party kinds, in the order
# data-mcp asks for them (`common.materialisation.frame_name.KIND_COLUMNS`), and the
# party totals cut.
_FLOW_FETCHED = {
    "format": "parquet",
    "bundle": False,
    "layout": "frame",
    "columns": ["party_kind", "party_class", "party_whole"],
    "without_party_totals": True,
}


async def test_a_call_over_a_frame_and_a_frame_computed_from_it_reads_one_root(
    store: _RecordingStore, runner: ReplayedRunner
) -> None:
    """Each donor's share of the yearly total computed from the same frame: the total
    is a stored recipe whose root names the frame's columns sorted, and the frame's
    own root names them alike, so dfo-apis reads one root and stores the share under
    the replay key the call names."""
    frame = provider_frame(
        {"France": (OFFICIAL, 100.0), "Germany": (OFFICIAL, 300.0)},
        years=("2021", "2022"),
        recipient_cells=True,
    )
    digest = frame_digest(frame)
    dataset = FrameRef(spec_id=f"spec_{digest}", content_version=f"cv_{digest}")
    held = FrameRef(spec_id=dataset.spec_id, content_version=f"cv_{digest[::-1]}")
    await store.put(held, frame=frame, trace=_trace(held), writer="test")
    await store.put_mint_record(MintRecord(frame=held, dataset=dataset, options=_FLOW_FETCHED))

    total = await verbs.aggregate(
        frame_ref=held.model_dump(), aggregation="sum", group_by=("time_period",)
    )
    spec_id, content_version = _ids(total)
    share = await verbs.share_of(
        frame_ref=held.model_dump(),
        denominator_frame_ref={"spec_id": spec_id, "content_version": content_version},
        numerator_by=("financingProvider",),
    )

    _ids(share)
    assert runner.requests[-1]["tree"]["inputs"]["data"]["rendering"]["columns"] == [
        "party_class",
        "party_kind",
        "party_whole",
    ]


# place_level ----------------------------------------------------------------------------

_COUNTRY = {"kind": "place_level", "column": _PLACE_TYPE, "level": "Country"}

type Verb = Callable[..., Awaitable[ToolResult]]

_VERBS: dict[str, tuple[Verb, dict[str, Any]]] = {
    "rank": (verbs.rank, {"rank_by": ("observationAbout",), "aggregation": "sum"}),
    "aggregate": (verbs.aggregate, {"aggregation": "sum", "group_by": ("time_period",)}),
    "share_of": (verbs.share_of, {"numerator_by": ("observationAbout",)}),
}


@pytest.mark.parametrize("verb", _VERBS)
async def test_place_level_computes_what_a_filter_then_the_verb_computes(
    store: InMemoryMaterialisationStore, verb: str
) -> None:
    fetched = await _fetch(store)
    call, arguments = _VERBS[verb]

    mixed = await call(frame_ref=fetched, **arguments)
    leveled = await call(frame_ref=fetched, place_level="Country", **arguments)
    filtered = await verbs.filter_verb(frame_ref=fetched, predicates=(_COUNTRY,))
    spec_id, content_version = _ids(filtered)
    then = await call(
        frame_ref={"spec_id": spec_id, "content_version": content_version}, **arguments
    )

    assert mixed.structured_content is not None
    assert (mixed.structured_content["code"], mixed.structured_content["fix"]["place_level"]) == (
        "place_levels_mixed",
        "Country",
    )
    assert _ids(leveled) == _ids(then)
