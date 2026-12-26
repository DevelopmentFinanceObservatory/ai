"""`harness.cards.rolling.cards`: the rules every `write_component` passes, as
`RollingCards.admit` applies them, and the test for a year in a title.

An `ops_` frame and its recipe are those dfo-apis' version 1 analysis runner computed,
replayed from its recorded answers (`conftest.runner`): one reporter of three holds 2023, so
the latest year over all three is 2022. A `/v2` frame is known from its dataset's definition
and its version's facts, which `_Datasets` answers.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import weakref
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx2
import pytest
from analysis_mcp.runner import verbs
from analysis_mcp.runner.derived import DerivedUnread
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records import record_lookup
from common.materialisation.records.mint_record import (
    DEFAULT_MINT_OPTIONS,
    MintRecord,
    read_mint_record,
)
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.materialisation.stores.holder import StoreUnread, get_store, set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline, use_call_deadline
from common.service.caller import (
    MCP_SURFACE,
)
from common.service.lifecycle import LIFECYCLE
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.settings import Settings as DataSettings
from data_mcp.upstream.client import UpstreamClient
from dfo_analysis_engine.spec.rolling import canonical_populations
from dfo_frame_grammar import Frame
from harness.cards.rolling import cards as rolling_cards
from harness.cards.rolling.cards import (
    CardWithheld,
    RollingCards,
    WindowUnread,
    card_selection,
    relative_offsets,
    title_refusal,
    written_title_refusal,
)
from harness.pipeline.contracts import HarnessCode
from testkit import identity_v2
from testkit.derives import recording
from testkit.stub_transport import StubTransport, off_contract
from testkit.v2_contract import dataset as dataset_document
from testkit.v2_contract import problem_response, version_facts

from ...support.cards.rolling_cards import (
    BRITAIN,
    FRANCE,
    REPORTERS,
    SPEC,
    STAT_VAR,
    VIEW,
    Dataset,
    Platform,
    Scene,
    WindowDefinitions,
    Wire,
    apis_definitions,
    one_reporter_ahead,
    reporter_frame,
    reporter_rows,
    shared_wire,
    wire_identity,
    yearly,
)


@pytest.fixture
async def scene(runner: Any) -> AsyncIterator[Scene]:
    async with one_reporter_ahead(runner) as made:
        yield made


EVERY_SERIES = [{"spec_id": SPEC, "bindings": {}}]


@pytest.mark.parametrize(
    ("select", "bound", "selection"),
    [
        pytest.param(
            {"reporter": [BRITAIN, FRANCE], "stat_var": STAT_VAR},
            frozenset(),
            {"reporter": sorted([BRITAIN, FRANCE])},
            id="fewer-values-than-the-view-holds",
        ),
        pytest.param(
            {"reporter": list(REPORTERS), "stat_var": STAT_VAR},
            frozenset(),
            {},
            id="every-value-of-the-view",
        ),
        pytest.param(
            {"reporter": list(REPORTERS)},
            frozenset({"reporter"}),
            {"reporter": sorted(REPORTERS)},
            id="every-value-of-a-dimension-the-frame-binds",
        ),
        pytest.param(
            {"sector": "dcid:Health"},
            frozenset(),
            {"sector": ["dcid:Health"]},
            id="a-dimension-the-view-does-not-count",
        ),
    ],
)
def test_a_select_dimension_counts_when_the_frame_binds_it_or_it_narrows_the_view(
    select: dict[str, Any], bound: frozenset[str], selection: dict[str, list[str]]
) -> None:
    assert card_selection(select, view=VIEW, bound=bound) == selection


async def _admit(
    cards: RollingCards, intent: dict[str, Any], *, platform: Platform | None = None, **args: Any
) -> dict[str, Any]:
    """The intent `admit` sends for a write of `intent`."""
    platform = platform or Platform()
    admitted = await cards.admit(
        {"intent": intent, **args},
        read_view=platform.view,
        read_stored=platform.stored,
    )
    return admitted.args["intent"]


def _card(frame_ref: Mapping[str, Any], **intent: Any) -> dict[str, Any]:
    return {
        "type": "bar_chart",
        "frame_ref": dict(frame_ref),
        "select": {"reporter": list(REPORTERS)},
        "title": "Growth by reporter",
        **intent,
    }


async def test_whether_a_frame_rolls_is_read_from_its_recipe_alone(scene: Scene) -> None:
    """Nothing of the turn that made a frame is needed to tell that it rolls, so
    a later turn editing its card reads the same answer."""
    rolling, recipe = await scene.rolling()
    fixed, _ = await scene.fixed()
    cards = RollingCards()

    frame = await cards.frame(rolling.model_dump())

    assert frame is not None
    assert (frame.ref, frame.populations) == (rolling, EVERY_SERIES)
    assert frame.recipe == recipe
    assert await cards.frame(fixed.model_dump()) is None
    assert await cards.frame(recipe["roots"][0]["frame"]) is None
    # A pair no verb computed has no recipe, so no card on it can roll.
    unknown = {"spec_id": "ops_" + "0" * 32, "content_version": "ocv_" + "0" * 32}
    assert await cards.frame(unknown) is None


@pytest.mark.parametrize(
    ("code", "retryable"),
    [("upstream_error", True), ("snapshot_not_found", False)],
    ids=["retryable", "not-served"],
)
async def test_a_retryable_failed_recipe_read_withholds_the_card_as_pending(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, code: str, retryable: bool
) -> None:
    """A read of a derived frame's recipe that may succeed later leaves open whether
    the frame rolls, so the card is withheld as pending; a frame dfo-apis does not
    serve has no recipe, and its cards are written as fixed."""
    del scene

    async def unread(ref: FrameRef) -> None:
        raise DerivedUnread(code=code, retryable=retryable, detail=f"read of {ref.spec_id}")

    monkeypatch.setattr(rolling_cards, "derived_recipe", unread)
    unknown = {"spec_id": "ops_" + "0" * 32, "content_version": "ocv_" + "0" * 32}
    cards = RollingCards()

    if retryable:
        with pytest.raises(CardWithheld) as withheld:
            await cards.frame(unknown)
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    else:
        assert await cards.frame(unknown) is None


async def test_a_card_drawing_the_series_the_frame_counted_is_written_as_asked(
    scene: Scene,
) -> None:
    ref, _ = await scene.rolling()
    card = _card(ref.model_dump(), select={"reporter": list(REPORTERS), "stat_var": STAT_VAR})

    assert await _admit(RollingCards(), card) == card


async def test_a_card_drawing_other_series_than_a_frame_of_the_version_1_runner_counted_is_refused(
    scene: Scene,
) -> None:
    """Nothing computes an `ops_` frame again, and the latest year of one reporter can differ
    from that of the three it was counted over. The words say to compute it anew."""
    ref, _ = await scene.rolling()
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})

    with pytest.raises(CardWithheld) as withheld:
        await _admit(RollingCards(), card)

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED
    assert "Compute it again" in withheld.value.refusal["message"]


type _Dataset = tuple[dict[str, Any], dict[str, Any]]


class _Datasets:
    """dfo-apis' dataset and version routes (routes 6 and 10) over `held`: a definition and
    its version's facts, by dataset id. `failing` answers 503 to both. `asked` lists the
    paths requested."""

    def __init__(self, held: Mapping[str, _Dataset]) -> None:
        self.held = held
        self.definition_refusal: str | None = None
        self.version_refusal: str | None = None
        self.redirects: dict[str, httpx2.Response] = {}
        self.failing = False
        self.asked: list[str] = []

    def client(self) -> LiveApisClient:
        return LiveApisClient(
            base_url="http://apis.test",
            transport=StubTransport(self._answer, apis="http://apis.test"),
            max_attempts=1,
        )

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.asked.append(request.url.path)
        if self.failing:
            return problem_response("service_unavailable")
        _, _, _, dataset, *version = request.url.path.split("/")
        if version and self.version_refusal:
            return problem_response(self.version_refusal)
        if not version and self.definition_refusal:
            return problem_response(self.definition_refusal)
        if dataset not in self.held:
            return self.redirects.get(dataset) or problem_response("dataset_unknown")
        definition, facts = self.held[dataset]
        if version:
            return httpx2.Response(200, json=version_facts(dataset, version[1], **facts))
        kind = "derived" if "steps" in definition else "base"
        return httpx2.Response(
            200, json=dataset_document(dataset, kind=kind, definition=definition)
        )


_CV = "cv_" + "0" * 32
_AID, _GROWTH, _RANKED = (f"spec_{letter * 32}" for letter in "abc")


def _derived(*steps: dict[str, Any], source: str = _AID, latest: str | None = None) -> _Dataset:
    facts: dict[str, Any] = {"inputs": {"in0": _CV}}
    if latest is not None:
        facts["resolved_periods"] = {"rule": "half1", "period": latest, "left_out": []}
    definition = identity_v2.edited("groupby-level", inputs={"in0": source}, steps=list(steps))
    return definition, facts


def _base(**window: Any) -> _Dataset:
    held = recording("sources").exchanges[0]["reply"]["body"]["definition"]
    return {**held, **({"window": window} if window else {})}, {}


_GROW = {
    "as": "step0",
    "input": "in0",
    "op": "growth",
    "operation": "relative",
    "period": {"from": {"latest": -3}, "to": "latest"},
}
_RANK = {
    "as": "latest",
    "input": "in0",
    "op": "rank",
    "by": "value",
    "order": "desc",
    "limit": 3,
    "period": 2022,
}


@asynccontextmanager
async def _served(held: Mapping[str, _Dataset]) -> AsyncIterator[_Datasets]:
    datasets = _Datasets(held)
    set_record_lookup(datasets.client())
    set_store(InMemoryMaterialisationStore())
    try:
        yield datasets
    finally:
        set_store(None)
        await reset_record_lookup()


@pytest.mark.parametrize(
    ("steps", "offsets"),
    [
        ([_GROW], {-3, 0}),
        ([{**_GROW, "period": {"from": "2019", "to": "latest"}}], {0}),
        ([{**_GROW, "period": {"from": "2019", "to": "2022"}}], set()),
        ([{"as": "step0", "input": "in0", "op": "keep", "period": {"last": 3}}], {-2, 0}),
        # A step, and an input, may be named `latest`.
        ([_RANK, {**_RANK, "as": "step1", "input": "latest"}], set()),
    ],
    ids=["growth", "fixed-start", "fixed", "last-years", "a-step-named-latest"],
)
def test_the_relative_years_of_a_derived_definition_are_counted_from_the_latest(
    steps: list[dict[str, Any]], offsets: set[int]
) -> None:
    assert relative_offsets(steps) == offsets


async def test_a_derived_dataset_rolls_by_its_definition_and_that_of_its_inputs() -> None:
    """A rank over a growth to the latest year moves when the growth does. Each pair is read
    once, and a title may name no year the calculation counted from the latest."""
    held = {
        _AID: _base(),
        _GROWTH: _derived(_GROW, latest="2022"),
        _RANKED: _derived(_RANK, source=_GROWTH),
    }
    async with _served(held) as datasets:
        cards = RollingCards()
        for dataset in (_GROWTH, _RANKED):
            ref = {"spec_id": dataset, "content_version": _CV}
            frame = await cards.frame(ref)
            assert frame is not None
            assert frame.periods == {"2019", "2022"}
            # The API counts the latest year over every series, so any of them may be drawn.
            card = _card(ref, select={"reporter": [FRANCE]}, title="Growth against 2015")
            assert await _admit(cards, card) == card
            with pytest.raises(CardWithheld) as withheld:
                await _admit(cards, _card(ref, title="Growth since 2019"))
            assert withheld.value.refusal["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
        asked = list(datasets.asked)
        await cards.frame({"spec_id": _RANKED, "content_version": _CV})
        assert datasets.asked == asked
        assert await cards.frame({"spec_id": _AID, "content_version": _CV}) is None


@pytest.mark.parametrize("code", ["not_found", "identity_quarantined"])
async def test_an_unreadable_definition_does_not_make_a_rolling_card_fixed(code: str) -> None:
    held = {_GROWTH: _derived(_GROW, latest="2022"), _AID: _base()}
    async with _served(held) as datasets:
        cards = RollingCards()
        ref = {"spec_id": _GROWTH, "content_version": _CV}
        datasets.definition_refusal = code
        with pytest.raises(CardWithheld) as withheld:
            await cards.frame(ref)
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED
        assert f"/v2/datasets/{_GROWTH}" in datasets.asked
        datasets.definition_refusal = None
        assert await cards.frame(ref) is not None


async def test_a_title_edit_needs_the_rolling_definition() -> None:
    async with _served({}) as datasets:
        datasets.definition_refusal = "not_found"
        ref = {"spec_id": _GROWTH, "content_version": _CV}
        platform = Platform({"cmp_1": {"stored_intent": _card(ref)}})
        with pytest.raises(CardWithheld) as withheld:
            await _admit(
                RollingCards(), {"title": "Growth in 2022"}, platform=platform, component_id="cmp_1"
            )
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED


async def test_a_missing_input_cannot_make_a_known_calculation_fixed() -> None:
    async with _served({_GROWTH: _derived(_GROW, latest="2022")}) as datasets:
        with pytest.raises(CardWithheld) as withheld:
            await RollingCards().frame({"spec_id": _GROWTH, "content_version": _CV})
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED
        assert datasets.asked[-1] == f"/v2/datasets/{_AID}"


@pytest.mark.parametrize(
    "code", ["version_unknown", "not_found", "version_expired", "version_withdrawn"]
)
async def test_only_a_known_absent_version_allows_a_fixed_card(code: str) -> None:
    async with _served({_GROWTH: _derived(_GROW, latest="2022")}) as datasets:
        datasets.version_refusal = code
        ref = {"spec_id": _GROWTH, "content_version": _CV}
        if code == "version_unknown":
            assert await RollingCards().frame(ref) is None
        else:
            with pytest.raises(CardWithheld) as withheld:
                await RollingCards().frame(ref)
            assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED
        assert datasets.asked[-1] == f"/v2/datasets/{_GROWTH}/versions/{_CV}"


async def test_a_bare_rolling_window_requires_an_answer_from_the_dataset_route() -> None:
    async with _served({}) as datasets:
        set_definition_store(WindowDefinitions(None, held=False))
        try:
            datasets.definition_refusal = "not_found"
            with pytest.raises(WindowUnread) as refused:
                await RollingCards().window({"spec_id": _GROWTH})
            assert refused.value.refusal["code"] == "frame_unavailable"
            datasets.definition_refusal = "dataset_unknown"
            assert await RollingCards().window({"spec_id": _GROWTH}) is None
            assert datasets.asked == [f"/v2/datasets/{_GROWTH}"] * 2
        finally:
            set_definition_store(None)


@pytest.mark.parametrize(
    ("case", "code"),
    [
        ("closed", HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW),
        ("open", None),
        ("unmapped", "frame_unavailable"),
        ("external", "frame_unavailable"),
        ("rollback", None),
    ],
)
async def test_a_bare_ops_alias_is_judged_on_the_mapped_datasets_window(
    monkeypatch: pytest.MonkeyPatch, case: str, code: str | None
) -> None:
    alias = "ops_" + "a" * 32
    canonical_path = f"/v2/datasets/{_GROWTH}"
    window = {"kind": "range", "from": 2014, "to": 2022} if case != "open" else {"kind": "all"}
    settings = DataSettings(
        v2_graph_enabled=case != "rollback", live_refresh_principal="refresh-grant"
    )
    async with (
        UpstreamClient(settings=settings) as graph,
        _served({_GROWTH: _derived(_GROW), _AID: _base(**window)}) as datasets,
    ):
        monkeypatch.setattr(rolling_cards, "data_client", lambda: graph)
        if case == "external":
            datasets.redirects[alias] = httpx2.Response(
                308, headers={"Location": f"https://elsewhere.test{canonical_path}"}
            )
        elif case == "unmapped":
            datasets.definition_refusal = "not_found"
        else:
            datasets.redirects[alias] = httpx2.Response(308, headers={"Location": canonical_path})
        card = _card({"spec_id": alias}, window=_WINDOW)
        if code is None:
            assert await _admit(RollingCards(), card) == card
        else:
            with pytest.raises(CardWithheld) as withheld:
                await _admit(RollingCards(), card)
            assert withheld.value.refusal["code"] == code
        expected = [] if case == "rollback" else [f"/v2/datasets/{alias}"]
        if case in {"closed", "open"}:
            expected += [canonical_path, f"/v2/datasets/{_AID}"]
        assert datasets.asked == expected


async def test_a_direct_200_cannot_certify_a_bare_ops_alias() -> None:
    alias = "ops_" + "a" * 32
    asked: list[str] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        canonical = dataset_document(_GROWTH, kind="derived", definition=_derived(_GROW)[0])
        return off_contract(
            httpx2.Response(200, json={**canonical, "id": alias}),
            reason="route 6 cannot return an ops_ dataset id",
        )

    origin = "http://apis.test"
    async with LiveApisClient(
        base_url=origin, transport=StubTransport(answer, apis=origin)
    ) as client:
        with pytest.raises(LiveApisError) as refused:
            await client.read_dataset_definition(dataset_id=alias)
    assert refused.value.code == "response_invalid"
    assert asked == [f"/v2/datasets/{alias}"]


@pytest.mark.parametrize("code", ["dataset_unknown", "dataset_not_carried_over"])
async def test_a_definition_known_to_be_absent_has_no_rolling_frame(code: str) -> None:
    async with _served({}) as datasets:
        datasets.definition_refusal = code
        ref = {"spec_id": _GROWTH, "content_version": _CV}
        assert await RollingCards().frame(ref) is None
        assert f"/v2/datasets/{_GROWTH}" in datasets.asked


async def test_a_derived_dataset_that_cannot_be_read_leaves_its_card_pending() -> None:
    """An outage leaves open whether the frame rolls, and the next write reads it again. A
    frame the store holds as a base dataset's needs no read."""
    held = {_GROWTH: _derived(_GROW, latest="2022"), _AID: _base()}
    async with _served(held) as datasets:
        datasets.failing = True
        cards = RollingCards()
        ref = {"spec_id": _GROWTH, "content_version": _CV}
        with pytest.raises(CardWithheld) as withheld:
            await cards.frame(ref)
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING

        asked = len(datasets.asked)
        base = await Dataset(get_store()).store(SPEC)
        assert await cards.frame(base.model_dump()) is None
        assert len(datasets.asked) == asked

        datasets.failing = False
        assert await cards.frame(ref) is not None


async def test_with_no_durable_store_only_a_frame_this_process_computed_is_read_as_derived(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A derived frame the process holds still rolls by its definition, and one it holds
    nothing of is drawn as given, with no read of dfo-apis."""
    async with _served({_GROWTH: _derived(_GROW, latest="2022"), _AID: _base()}) as datasets:
        monkeypatch.setattr(record_lookup._installed, "names_frames", False)
        ref = FrameRef(spec_id=_GROWTH, content_version=_CV)
        assert await RollingCards().frame(ref.model_dump()) is None
        assert datasets.asked == []

        held = await get_store().open(await Dataset(get_store()).store(SPEC))
        assert held is not None
        rows, _ = await held.read(max_rows=10_000)
        trace = MaterialisationTrace(
            upstream_trace={},
            spec_id=ref.spec_id,
            content_version=ref.content_version,
            options={},
            derivation={"inputs": {"in0": _CV}},
            rendered_content_version=ref.content_version,
        )
        await get_store().put(ref, frame=rows, trace=trace, writer=None)
        rolling = await RollingCards().frame(ref.model_dump())

    assert rolling is not None and rolling.periods == {"2019", "2022"}


@pytest.mark.parametrize("inputs", [1, 2])
async def test_a_derived_dataset_has_the_window_of_its_one_input(inputs: int) -> None:
    """A definition of steps states no years. The years of its one input are the frame's, so
    a period counted from the latest is refused on data that ends at a stated year; several
    inputs state none together."""
    definition, facts = _derived(_RANK)
    if inputs == 2:
        definition["inputs"]["in1"] = _GROWTH
    held = {_RANKED: (definition, facts), _AID: _base(kind="range", **{"from": 2010, "to": 2020})}
    async with _served(held):
        set_definition_store(WindowDefinitions(None, held=False))
        try:
            window = await RollingCards().window({"spec_id": _RANKED, "content_version": _CV})
        finally:
            set_definition_store(None)

    assert (window or {}).get("end_year") == (2020 if inputs == 1 else None)


_LATEST = {"anchor": "latest", "offset": 0}
_WINDOW = {"start": {"anchor": "latest", "offset": -4}, "end": _LATEST}


@pytest.mark.parametrize(
    ("title", "named"),
    [
        ("Growth to FY2022", "2022"),
        ("Growth, 2022Q4", "2022"),
        ("Growth to 2022", "2022"),
        ("Growth, 2019-2022", "2019"),
        ("Agenda 2030 progress", None),
        ("Growth since 2015", None),
        ("Growth of 12022 projects", None),
        ("Growth over the last three years", None),
    ],
)
def test_a_title_is_refused_for_naming_a_period_the_card_resolved(
    title: str, named: str | None
) -> None:
    """2019 and 2022 were worked out from the latest data; 2015 and 2030 were not."""
    refusal = title_refusal(title, {"2019", "2022"})

    if named is None:
        assert refusal is None
    else:
        assert refusal is not None
        assert (refusal["code"], refusal["fix"]) == (
            HarnessCode.TITLE_QUOTES_ROLLING_PERIOD,
            {"period": named},
        )
        assert named in refusal["message"]


async def _growth_to_the_latest_year_from_2019(scene: Scene) -> FrameRef:
    """Growth from the fixed year 2019 to the latest year, which is 2022."""
    root = await scene.root()
    populations = [{"spec_id": SPEC, "bindings": {}}]
    anchor = await verbs.resolve_anchor(populations=populations, roots=[root.model_dump()])
    assert anchor.structured_content is not None
    result = await verbs.growth(
        frame_ref=root.model_dump(),
        window_start="2019",
        window_end="2022",
        entity_by=("reporter",),
        rolling={
            "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
            "population": populations,
        },
        anchor_key=anchor.structured_content["anchor_key"],
    )
    assert result.structured_content is not None
    return FrameRef(
        spec_id=result.structured_content["spec_id"],
        content_version=result.structured_content["content_version"],
    )


async def test_a_rolling_frames_resolved_periods_leave_out_the_years_the_plan_fixed(
    scene: Scene,
) -> None:
    both_roll, _ = await scene.rolling()
    end_rolls = await _growth_to_the_latest_year_from_2019(scene)
    cards = RollingCards()

    moving = await cards.frame(both_roll.model_dump())
    fixed_start = await cards.frame(end_rolls.model_dump())

    assert moving is not None
    assert fixed_start is not None
    assert moving.periods == {"2019", "2022"}
    assert fixed_start.periods == {"2022"}
    # "Since 2019" names the fixed start of one frame and a moving bound of the other.
    since = _card(end_rolls.model_dump(), title="Growth since 2019")
    assert await _admit(cards, since) == since
    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, _card(both_roll.model_dump(), title="Growth since 2019"))
    assert withheld.value.refusal["fix"] == {"period": "2019"}


async def test_a_title_on_a_fixed_or_dataset_frame_may_name_any_year(scene: Scene) -> None:
    fixed, recipe = await scene.fixed()
    cards = RollingCards()

    for ref in (fixed.model_dump(), recipe["roots"][0]["frame"]):
        card = _card(ref, title="Growth, 2019-2022")
        assert await _admit(cards, card) == card


@pytest.mark.parametrize(
    ("intent", "named"),
    [
        pytest.param({"window": _WINDOW}, "2020", id="relative-window"),
        pytest.param({"window": {"start": "2020", "end": _LATEST}}, "2024", id="relative-end"),
        pytest.param(
            {"change": {"basis": [{**_LATEST, "offset": -1}, _LATEST]}},
            "2023",
            id="relative-change",
        ),
        pytest.param({"window": {"start": "2020", "end": "2024"}}, None, id="named-years"),
        pytest.param({}, None, id="no-period"),
    ],
)
def test_a_stored_cards_title_is_held_to_the_periods_its_relative_ones_resolved_to(
    intent: dict[str, Any], named: str | None
) -> None:
    refusal = written_title_refusal(
        intent,
        title="Aid 2020 to 2024, against 2023",
        window={"start": "2020", "end": "2024"},
        basis=["2023", "2024"],
    )

    assert (refusal["fix"]["period"] if refusal else None) == named


async def test_a_card_stating_a_relative_period_is_marked_for_the_check_after_its_write(
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, recipe = await scene.rolling()
    dataset = recipe["roots"][0]["frame"]
    cards = RollingCards()
    # No stored object states the dataset's window here; the window rule has its own tests.
    monkeypatch.setattr(cards, "window", Platform().window)
    platform = Platform()

    async def marked(**intent: Any) -> bool:
        admitted = await cards.admit(
            {"intent": _card(dataset, **intent)},
            read_view=platform.view,
            read_stored=platform.stored,
        )
        return admitted.stored_card is not None

    assert await marked(window=_WINDOW, title="Aid, 2020-2024") is True
    assert await marked(window={"start": "2015", "end": "2020"}) is False


@pytest.mark.parametrize(
    ("requested", "refused"),
    [
        pytest.param({"kind": "range", "start_year": 2015, "end_year": 2024}, True, id="closed"),
        pytest.param({"kind": "range", "start_year": 2015}, False, id="open-end"),
        pytest.param({"kind": "all"}, False, id="all"),
        pytest.param(None, False, id="no-definition-held"),
    ],
)
async def test_a_relative_period_is_refused_on_data_defined_to_end_at_a_stated_year(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, requested: dict[str, Any] | None, refused: bool
) -> None:
    _, recipe = await scene.rolling()
    dataset = recipe["roots"][0]["frame"]
    cards = RollingCards()
    moving = _card(dataset, window=_WINDOW)

    # A revise adding a relative window to a card of named years meets the same rule.
    platform = Platform({"cmp_1": {"stored_intent": _card(dataset)}})
    platform.requested_window = requested
    monkeypatch.setattr(cards, "window", platform.window)
    for write, args in ((moving, {}), ({"window": _WINDOW}, {"component_id": "cmp_1"})):
        if refused:
            with pytest.raises(CardWithheld) as withheld:
                await _admit(cards, write, platform=platform, **args)
            assert withheld.value.refusal["code"] == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW
        else:
            assert await _admit(cards, write, platform=platform, **args) == write
    # Named years are drawn on any definition.
    named = _card(dataset, window={"start": "2015", "end": "2020"})
    assert await _admit(cards, named, platform=platform) == named


async def test_a_revise_is_judged_as_the_stored_card_with_the_patch_merged_in(
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref, recipe = await scene.rolling()
    stored = _card(ref.model_dump())
    # A stat card on the dataset frame, comparing the latest year with the one before.
    compared = {
        "type": "stat_card",
        "frame_ref": recipe["roots"][0]["frame"],
        "title": "Aid against the year before",
        "change": {"basis": [{**_LATEST, "offset": -1}, _LATEST]},
    }
    platform = Platform(
        {
            "cmp_1": {"stored_intent": stored},
            "cmp_2": {
                "stored_intent": compared,
                "resolved_payload": {"component": {"change": {"basis": ["2021", "2022"]}}},
            },
        }
    )
    cards = RollingCards()
    # No stored object states the dataset's window here; the window rule has its own tests.
    monkeypatch.setattr(cards, "window", Platform().window)

    async def revise(patch: dict[str, Any], component_id: str = "cmp_1") -> str | None:
        """The code the revise `patch` is refused with, `None` when it is sent."""
        try:
            sent = await _admit(cards, patch, platform=platform, component_id=component_id)
        except CardWithheld as withheld:
            return withheld.refusal["code"]
        assert sent == patch
        return None

    # A title naming a period the stored card's `change.basis` resolved is refused.
    assert await revise({"title": "Aid in 2022 against 2021"}, "cmp_2") == (
        HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    )
    assert await revise({"title": "Aid in 2015 against 2010"}, "cmp_2") is None
    # A patch stating new relative periods is judged on what the new revision resolves.
    for patch, judged_after in (
        ({"change": {"basis": [{**_LATEST, "offset": -2}, _LATEST]}}, True),
        ({"change": {"basis": ["2015", "2020"]}}, False),
    ):
        admitted = await cards.admit(
            {"intent": patch, "component_id": "cmp_2"},
            read_view=platform.view,
            read_stored=platform.stored,
        )
        assert (admitted.stored_card is not None) is judged_after
    # A patch that moves the periods a card resolves is judged after the write
    # alone, as the stored card with the patch merged in, even with a title naming
    # a period the stored revision resolved.
    moved = await cards.admit(
        {
            "intent": {"select": {"reporter": [FRANCE]}, "title": "Aid in 2022"},
            "component_id": "cmp_2",
        },
        read_view=platform.view,
        read_stored=platform.stored,
    )
    assert moved.stored_card == {
        **compared,
        "select": {"reporter": [FRANCE]},
        "title": "Aid in 2022",
    }
    platform.stored_reads.clear()

    # A patch that can break no rule is sent without reading the stored card.
    assert await revise({"title": "Growth of each reporter"}) is None
    assert platform.stored_reads == []
    assert await revise({"title": "Growth, 2019-2022"}) == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    assert await revise({"title": "Growth of 2030 targets"}) is None
    assert await revise({"select": {"reporter": sorted(REPORTERS)}}) is None
    # Other series need the calculation made anew, which a revise cannot do.
    assert (
        await revise({"select": {"reporter": [FRANCE]}})
        == HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME
    )


async def _other_datasets(scene: Scene, *spec_ids: str) -> None:
    """Hold a frame for each of `spec_ids` beside `SPEC`, every reporter 2019 to 2021."""
    for spec_id in spec_ids:
        scene.dataset.others[spec_id] = Frame.build(
            role_keys=["reporter"],
            rows=reporter_rows(
                {reporter: yearly(range(2019, 2022), start=1.0) for reporter in REPORTERS},
                stat_var=f"dcid:{spec_id[-4:]}",
            ),
        )


async def test_a_card_drawing_every_series_on_a_rolling_step_joined_beside_its_anchors_other_root_is_written_as_asked(
    scene: Scene,
) -> None:
    """A rolling filter on A whose anchor was taken over A and B, joined beside
    the whole of B: the runner stores the anchor as resolved over both roots,
    and the tree reads both, though it rolls over A alone. A card drawing every
    series is written on it."""
    gni = "spec_" + "b" * 32
    await _other_datasets(scene, gni)
    kept = await scene.since(await scene.root(), spec_ids=[SPEC, gni])
    ref = await scene.joined(kept, await scene.root(spec_id=gni), join_keys=("reporter",))
    cards = RollingCards()
    assert (await _admit(cards, _card(ref.model_dump())))["frame_ref"] == ref.model_dump()


async def test_a_rolling_recipe_with_no_anchor_is_refused(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dfo-apis' runner gives every rolling tree an anchor, so a rolling recipe
    with a null one is refused rather than written on as a frame with an anchor.
    The recipe is the runner's for a join of two rolling filters, its anchor
    removed."""
    gni = "spec_" + "b" * 32
    await _other_datasets(scene, gni)
    both = [SPEC, gni]
    s1, s2 = [
        await scene.since(await scene.root(spec_id=spec_id), spec_ids=both) for spec_id in both
    ]
    joined, recipe = await scene.stored(await scene.joined(s1, s2, join_keys=("reporter",)))
    assert recipe["anchor"] is not None

    reads: list[FrameRef] = []

    async def anchorless(ref: FrameRef) -> dict[str, Any]:
        reads.append(ref)
        return {**recipe, "anchor": None}

    monkeypatch.setattr(rolling_cards, "derived_recipe", anchorless)
    cards = RollingCards()

    raised: list[weakref.ref[CardWithheld]] = []
    for _ in range(2):
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, _card(joined.model_dump()))
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED
        raised.append(weakref.ref(withheld.value))
        del withheld
    gc.collect()
    # The refusal is kept under the frame's pair, so the recipe is read once, and
    # kept as data, so no raised exception, with the frames its traceback holds,
    # outlives its raise.
    assert reads == [joined]
    assert [ref() for ref in raised] == [None, None]

    # A revise of the title alone draws the stored card on the periods it holds, so
    # it meets the checks of a frame that does not roll. Any other revise is refused.
    platform = Platform(
        {
            "cmp_1": {
                "stored_intent": {
                    "type": "stat_card",
                    "frame_ref": joined.model_dump(),
                    "title": "Aid against the year before",
                    "change": {"basis": [{**_LATEST, "offset": -1}, _LATEST]},
                },
                "resolved_payload": {"component": {"change": {"basis": ["2021", "2022"]}}},
            }
        }
    )

    async def revise(patch: dict[str, Any]) -> str | None:
        try:
            await _admit(cards, patch, platform=platform, component_id="cmp_1")
        except CardWithheld as withheld:
            return withheld.refusal["code"]
        return None

    assert await revise({"title": "Aid in 2022 against 2021"}) == (
        HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    )
    assert await revise({"title": "Aid in 2015 against 2010"}) is None
    assert (
        await revise({"title": "Aid in 2015", "select": {"reporter": [FRANCE]}})
        == HarnessCode.ROLLING_REPLAY_REFUSED
    )


def _predicate_no_object(tree: dict[str, Any]) -> None:
    tree["op_spec"]["parameters"]["predicates"] = ["time_period >= 2021"]


def _category_match_without_column(tree: dict[str, Any]) -> None:
    tree["op_spec"]["parameters"]["predicates"] = [{"kind": "category_match", "values": ["x"]}]


def _entity_binding_no_mapping(tree: dict[str, Any]) -> None:
    tree["op_spec"]["parameters"]["left_entity"] = "reporter"


def _on_under_a_verb_without_sides(tree: dict[str, Any]) -> None:
    tree["op_spec"]["verb"] = "join"
    tree["op_spec"]["parameters"]["on"] = {"reporter": "reporter"}


def _on_a_string(tree: dict[str, Any]) -> None:
    tree["op_spec"]["verb"] = "sum_of"
    tree["op_spec"]["parameters"]["on"] = "reporter"


@pytest.mark.parametrize(
    "break_tree",
    [
        _predicate_no_object,
        _category_match_without_column,
        _entity_binding_no_mapping,
        _on_under_a_verb_without_sides,
        _on_a_string,
    ],
)
async def test_a_card_on_a_tree_the_engine_cannot_walk_is_withheld(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, break_tree: Callable[[dict[str, Any]], None]
) -> None:
    """A tree the engine's walk raises on, whether it refuses it (`op_spec_invalid`)
    or meets a spec that lacks a field it reads, withholds the card as
    `rolling_replay_refused`."""
    ref, _ = await scene.rolling()

    def unwalkable(tree: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        broken = json.loads(json.dumps(tree))
        break_tree(broken)
        return canonical_populations(broken, *args, **kwargs)

    monkeypatch.setattr(rolling_cards, "canonical_populations", unwalkable)
    cards = RollingCards()

    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, _card(ref.model_dump(), select={"reporter": FRANCE}))
    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED


async def test_a_card_written_after_its_write_is_refused_logs_on_the_callers_logger(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`written` logs a title refused after its write on the logger it is given, so
    Studio's refusals stay under `harness.studio.clients.executor`."""
    platform = Platform()
    intent = {
        "type": "line_chart",
        "frame_ref": None,
        "window": {"start": {"anchor": "latest", "offset": -3}, "end": {"anchor": "latest"}},
        "title": "Exports in 2024",
    }

    async def send(_: Any) -> dict[str, Any]:
        return {}

    def drawn(_: Any) -> rolling_cards.DrawnPeriods:
        return rolling_cards.DrawnPeriods(
            component_id="cmp_x",
            title="Exports in 2024",
            window={"start": "2021", "end": "2024"},
            basis=None,
        )

    callers = logging.getLogger("caller.test")
    with caplog.at_level(logging.WARNING), pytest.raises(CardWithheld):
        await RollingCards().written(
            {"intent": intent},
            read_view=platform.view,
            read_stored=platform.stored,
            send=send,
            drawn=drawn,
            log=callers,
        )

    assert [r.name for r in caplog.records if "withheld for component_id" in r.getMessage()] == [
        "caller.test"
    ]


@pytest.mark.parametrize(
    ("window", "reads"),
    [
        pytest.param({"start": {"anchor": "latest", "offset": -3}}, 1, id="relative-period"),
        pytest.param({"start": "2019", "end": "2022"}, 0, id="fixed-period"),
        pytest.param(None, 0, id="no-window"),
    ],
)
async def test_the_window_is_read_only_for_a_card_the_closed_window_rule_judges(
    monkeypatch: pytest.MonkeyPatch, window: dict[str, Any] | None, reads: int
) -> None:
    """`RollingCards.window` is asked for a card stating a relative period on a frame that
    does not roll, and for no other write."""
    asked: list[Mapping[str, Any]] = []

    async def read_window(frame_ref: Mapping[str, Any]) -> None:
        asked.append(frame_ref)

    frame = {"spec_id": "spec_" + "a" * 32, "content_version": "ocv_" + "a" * 32}
    platform = Platform()
    intent = _card(frame) if window is None else _card(frame, window=window)

    cards = RollingCards()
    monkeypatch.setattr(cards, "window", read_window)
    await cards.admit({"intent": intent}, read_view=platform.view, read_stored=platform.stored)

    assert len(asked) == reads


async def test_a_definition_the_store_misses_is_read_from_dfo_apis(scene: Scene) -> None:
    """The window of a derived frame resting on one retrieval is that of the definition its
    root names. A definition store that misses it, as on an instance that never fetched the
    data, reads it from dfo-apis' definition of the dataset version the root was minted from
    (`GET /api/datasets/{spec_id}/{content_version}/definition`), so a relative period on a definition
    ending at 2020 is refused there too; a store that holds it asks dfo-apis nothing."""
    ref, recipe = await scene.fixed()
    dataset = read_mint_record(recipe["roots"][0]).dataset
    closed = {"kind": "range", "start_year": 2010, "end_year": 2020}
    card = _card(ref.model_dump(), window=_WINDOW)
    asked: list[str] = []
    set_record_lookup(apis_definitions(closed, asked=asked))
    try:
        set_definition_store(WindowDefinitions(None, held=False))
        with pytest.raises(CardWithheld) as withheld:
            await _admit(RollingCards(), card)
        missed = list(asked)
        set_definition_store(WindowDefinitions({"kind": "range", "start_year": 2010}))
        admitted = await _admit(RollingCards(), card)
    finally:
        set_definition_store(None)
        await reset_record_lookup()

    assert withheld.value.refusal["code"] == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW
    assert missed == [f"/api/datasets/{dataset.spec_id}/{dataset.content_version}/definition"]
    assert admitted == card
    assert asked == missed


_DERIVED = {"spec_id": "ops_" + "a" * 32, "content_version": "ocv_" + "a" * 32}


def _unmigrated_recipe(frame: FrameRef) -> dict[str, Any]:
    return {"tree": {"frame": _DERIVED, "root": 0}, "roots": [{"bogus": True}], "anchor": None}


def _unheld_recipe(frame: FrameRef) -> dict[str, Any]:
    raise DerivedUnread(code="recipe_not_found", retryable=False, detail=frame.spec_id)


@pytest.mark.parametrize(
    ("recipe", "code"),
    [
        pytest.param(_unmigrated_recipe, "frame_integrity_failed", id="unmigrated-recipe"),
        pytest.param(_unheld_recipe, "recipe_not_found", id="recipe-dfo-apis-lacks"),
    ],
)
async def test_one_card_on_a_derived_frame_reads_its_recipe_once(
    monkeypatch: pytest.MonkeyPatch,
    recipe: Callable[[FrameRef], dict[str, Any]],
    code: str,
) -> None:
    """The window read rests on the recipe `admit` read for the card, kept whether or not
    the frame rolls, so a recipe no migration settles and one dfo-apis does not hold are
    each read once for the card."""
    reads: list[FrameRef] = []

    async def recipe_of(frame: FrameRef) -> dict[str, Any]:
        reads.append(frame)
        return recipe(frame)

    monkeypatch.setattr(rolling_cards, "_recipe_of", recipe_of)
    monkeypatch.setattr(rolling_cards, "_rolling_populations", lambda _: [])
    monkeypatch.setattr(rolling_cards, "_settled", lambda _: False)

    with pytest.raises(CardWithheld) as withheld:
        await _admit(RollingCards(), _card(_DERIVED, window=_WINDOW))

    assert withheld.value.refusal["code"] == code
    assert len(reads) == 1


_FULL_SPEC = "spec_" + "5" * 32


@pytest.mark.parametrize(
    ("frame_ref", "held", "code"),
    [
        pytest.param(
            {"spec_id": _FULL_SPEC, "content_version": "cv_" + "b" * 32, "label": "Aid"},
            True,
            HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW,
            id="pair-with-an-extra-key",
        ),
        pytest.param(
            {"spec_id": _FULL_SPEC},
            True,
            HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW,
            id="bare-spec-id-definition-held",
        ),
        pytest.param({"spec_id": _FULL_SPEC}, False, None, id="bare-spec-id-store-misses"),
        pytest.param({"spec_id": "ops_" + "a" * 32}, True, None, id="bare-ops-id"),
        pytest.param(
            {"spec_id": "ops_abc", "content_version": "ocv_abc"}, True, None, id="short-ops-id"
        ),
        pytest.param(
            {"spec_id": "spec_abc", "content_version": "cv_abc"}, True, None, id="short-spec-id"
        ),
        pytest.param(
            {"spec_id": _FULL_SPEC, "content_version": "cv_abc"},
            True,
            None,
            id="short-content-version",
        ),
    ],
)
async def test_a_card_is_judged_on_the_frame_its_write_draws(
    monkeypatch: pytest.MonkeyPatch, frame_ref: dict[str, Any], held: bool, code: str | None
) -> None:
    """A card is judged on the frame its write draws, read from the `frame_ref`'s
    `spec_id` and `content_version` alone, as presentation-mcp reads them: a pair with
    another key is judged on its pair, and a `spec_` id passed alone on its own definition,
    a store miss leaving it written as asked. A ref whose ids fail their patterns names no
    stored frame, so the card is written as asked, reading nothing, and the platform
    refuses the ref itself."""
    reads: list[FrameRef] = []

    async def recipe_of(frame: FrameRef) -> dict[str, Any]:
        reads.append(frame)
        raise AssertionError("a recipe was read")

    async def no_record(spec_id: str, content_version: str, **_: Any) -> RecordVerdict:
        return RecordVerdict(verdict=Verdict.SEND_AS_GIVEN)

    monkeypatch.setattr(rolling_cards, "_recipe_of", recipe_of)
    monkeypatch.setattr(rolling_cards, "frame_verdict", no_record)
    closed = {"kind": "range", "start_year": 2010, "end_year": 2020}
    definitions = WindowDefinitions(closed, held=held)
    card = _card(frame_ref, window=_WINDOW)
    set_definition_store(definitions)
    try:
        if code is None:
            assert await _admit(RollingCards(), card) == card
        else:
            with pytest.raises(CardWithheld) as withheld:
                await _admit(RollingCards(), card)
            assert withheld.value.refusal["code"] == code
    finally:
        set_definition_store(None)

    assert reads == []


_DATASET_FRAME = FrameRef(spec_id="spec_" + "5" * 32, content_version="cv_" + "b" * 32)


def _failing_apis(fault: str) -> LiveApisClient:
    """A dfo-apis client whose version manifest read fails as `fault` names, and whose `/v2`
    routes hold no such dataset."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/v2/datasets/"):
            return problem_response("dataset_unknown")
        match fault:
            case "transport":
                raise httpx2.ConnectError("refused", request=request)
            case "503":
                body = {"code": "service_unavailable", "retryable": True, "detail": "busy"}
                return httpx2.Response(503, json=body)
            case "500":
                body = {"code": "internal_error", "retryable": False, "detail": "broken"}
                return httpx2.Response(500, json=body)
            case "401":
                body = {"code": "unauthenticated", "retryable": False, "detail": "expired"}
                return httpx2.Response(401, json=body)
            case "410":
                body = {"code": "artifact_expired", "retryable": False, "detail": "aged out"}
                return httpx2.Response(410, json=body)
        raise AssertionError(fault)

    return LiveApisClient(
        base_url="http://apis.test",
        transport=StubTransport(answer, apis="http://apis.test"),
        max_attempts=1,
    )


@pytest.mark.parametrize("scoped", [True, False], ids=["scope-states-it", "scope-silent"])
@pytest.mark.parametrize(
    ("fault", "unread"),
    [
        pytest.param("transport", "service_unavailable", id="transport"),
        pytest.param("503", "service_unavailable", id="503-retryable"),
        pytest.param("500", "service_unavailable", id="500-not-retryable"),
        pytest.param("401", "service_unavailable", id="401"),
        pytest.param("410", "artifact_expired", id="410-artifact-expired"),
    ],
)
async def test_a_failed_dfo_apis_version_read_falls_to_the_records_scope(
    monkeypatch: pytest.MonkeyPatch, fault: str, unread: str, scoped: bool
) -> None:
    """A dataset frame whose definition the store misses, and whose version dfo-apis fails
    to serve, is judged by the window its mint record's `scope` states. Only when the scope
    states none is the card refused, with the failure's class: unread and to repeat for a
    read a repeat may mend, dfo-apis' code for a version it no longer holds."""
    closed = {"kind": "range", "start_year": 2010, "end_year": 2020}
    record = MintRecord(
        frame=_DATASET_FRAME,
        dataset=FrameRef(spec_id="spec_" + "d" * 32, content_version="cv_" + "d" * 32),
        options=dict(DEFAULT_MINT_OPTIONS),
        scope={"window": closed} if scoped else {},
    )

    async def verdict(spec_id: str, content_version: str, **_: Any) -> RecordVerdict:
        return RecordVerdict(verdict=Verdict.READ, record=record)

    monkeypatch.setattr(rolling_cards, "frame_verdict", verdict)
    set_record_lookup(_failing_apis(fault))
    set_definition_store(WindowDefinitions(None, held=False))
    try:
        with pytest.raises(CardWithheld) as withheld:
            await _admit(RollingCards(), _card(_DATASET_FRAME.model_dump(), window=_WINDOW))
    finally:
        set_definition_store(None)
        await reset_record_lookup()

    expected = HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW if scoped else unread
    assert withheld.value.refusal["code"] == expected
    retry = withheld.value.refusal["retry_mode"]
    assert (retry == RetryMode.RETRY_AFTER_DELAY) is (
        not scoped and unread == "service_unavailable"
    )


@pytest.mark.parametrize(
    ("surface", "expected"), [(None, "studio"), (MCP_SURFACE, MCP_SURFACE)], ids=["studio", "mcp"]
)
async def test_a_window_read_runs_as_shared_work_for_the_surface_of_the_cards(
    surface: str | None, expected: str
) -> None:
    """The read no caller owns names no conversation or turn, as the work a card joins
    does, and serves the surface the cards are for."""
    wires: list[Wire] = []

    async def read() -> Any:
        wires.append(wire_identity())
        return {"kind": "range", "start_year": 2010}

    cards = RollingCards(**({} if surface is None else {"surface": surface}))

    window = await cards.kept_window({"spec_id": "spec_a", "content_version": "ocv_a"}, read)

    assert window == {"kind": "range", "start_year": 2010}
    assert wires == [shared_wire(expected)]


async def test_a_window_read_has_its_own_limit_whoever_waits_on_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read that never ends is stopped at `WINDOW_READ_LIMIT_S`, even with a caller that
    waits on it; it keeps no answer and leaves no read in flight."""
    monkeypatch.setattr(rolling_cards, "WINDOW_READ_LIMIT_S", 0.05)

    async def hung() -> Any:
        await asyncio.Event().wait()

    cards = RollingCards()

    async with asyncio.timeout(5):
        with pytest.raises(TimeoutError):
            await cards.kept_window({"spec_id": "spec_a", "content_version": "ocv_a"}, hung)
    await asyncio.sleep(0)

    assert not cards._windows
    assert not cards._window_flights


def _names_no_frame(asked: list[str]) -> LiveApisClient:
    """A dfo-apis client whose rendering-name route names no frame
    (`snapshot_not_found`), recording each path asked, and whose `/v2` version route,
    asked first of a pair the store lacks, serves no version under it."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path.startswith("/v2/datasets/"):
            return problem_response("version_unknown")
        asked.append(request.url.path)
        problem = {"code": "snapshot_not_found", "retryable": False, "detail": "none"}
        return httpx2.Response(404, json=problem)

    return LiveApisClient(
        base_url="http://apis.test",
        transport=StubTransport(answer, apis="http://apis.test"),
        max_attempts=1,
    )


@pytest.mark.parametrize("starter_s", [40.0, 0.4], ids=["starter-has-time", "starter-near-end"])
async def test_a_window_read_a_call_joins_runs_on_no_starters_deadline(starter_s: float) -> None:
    """Two calls on one dataset frame share one window read. The read belongs to neither,
    so the record lookup it makes runs to its own bound whatever time the call that
    started it has left, and the call that joined it, with 40 s, gets the window."""
    window = {"kind": "range", "start_year": 2010}
    asked: list[str] = []
    set_record_lookup(_names_no_frame(asked))
    set_definition_store(WindowDefinitions(window))
    cards = RollingCards()

    async def call(seconds: float) -> Any:
        with use_call_deadline(CallDeadline.after(seconds)):
            return await cards.window(_DATASET_FRAME.model_dump())

    try:
        starter = asyncio.create_task(call(starter_s))
        joiner = asyncio.create_task(call(40.0))
        await asyncio.sleep(0)
        assert len(cards._window_flights) == 1  # the control: the second call joined
        outcomes = await asyncio.gather(starter, joiner, return_exceptions=True)
    finally:
        set_definition_store(None)
        await reset_record_lookup()

    joined = outcomes[1]
    assert not isinstance(joined, WindowUnread), joined.refusal
    assert joined == window
    assert len(asked) == 1


async def _reads_nothing(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("a card needing no shared work read something")


@pytest.mark.parametrize(
    "args",
    [
        {"intent": "no mapping"},
        {"intent": _card(_DATASET_FRAME.model_dump(), select={"reporter": [FRANCE]})},
        {"intent": {"title": "Growth by reporter"}, "component_id": "card_a"},
    ],
    ids=["no_intent", "dataset_frame", "revise_breaking_no_rule"],
)
async def test_a_write_needing_no_shared_work_goes_through_once_the_gate_shuts(
    args: dict[str, Any],
) -> None:
    """A write that needs no read, replay or kept frame is admitted as it is after the
    process lifecycle's gate has shut, and reads nothing."""
    cards = RollingCards()
    LIFECYCLE.shut()

    admitted = await cards.admit(args, read_view=_reads_nothing, read_stored=_reads_nothing)

    assert admitted.args == args


async def test_a_window_read_after_the_gate_shuts_reads_nothing() -> None:
    await LIFECYCLE.close()

    with pytest.raises(WindowUnread) as unread:
        await RollingCards().kept_window(_DATASET_FRAME.model_dump(), _reads_nothing)

    assert unread.value.code == "service_unavailable"


async def test_a_dataset_frame_does_not_roll_once_the_gate_shuts() -> None:
    """`describe_frame`'s rolling check of a dataset frame needs no shared work."""
    LIFECYCLE.shut()

    assert await RollingCards().frame(_DATASET_FRAME.model_dump()) is None


@pytest.mark.parametrize("has_version", [False, True])
async def test_registered_v1_base_without_definition_is_fixed_after_trace_ages_out(
    monkeypatch: pytest.MonkeyPatch, has_version: bool
) -> None:
    original = _Datasets._answer

    def registered(self: _Datasets, request: httpx2.Request) -> httpx2.Response:
        if request.url.path == f"/v2/datasets/{_AID}":
            self.asked.append(request.url.path)
            latest = (
                {
                    "id": _CV,
                    "retention": "kept",
                    "built_at": version_facts(_AID, _CV)["built_at"],
                    "href": f"/v2/datasets/{_AID}/versions/{_CV}",
                }
                if has_version
                else None
            )
            return httpx2.Response(200, json=dataset_document(_AID, latest_version=latest))
        return original(self, request)

    monkeypatch.setattr(_Datasets, "_answer", registered)
    async with _served({}) as datasets:
        ref = {"spec_id": _AID, "content_version": _CV}
        assert await RollingCards().frame(ref) is None
        assert datasets.asked == [f"/v2/datasets/{_AID}"]


@pytest.mark.parametrize("code", ["not_found", "forbidden", "response_invalid"])
async def test_a_permanently_unreadable_recipe_never_makes_the_card_fixed(
    monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    async def unread(ref: FrameRef) -> None:
        raise DerivedUnread(code=code, retryable=False, detail="cannot read recipe")

    monkeypatch.setattr(rolling_cards, "derived_recipe", unread)
    with pytest.raises(CardWithheld) as withheld:
        await RollingCards().frame(_DERIVED)
    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED

    with pytest.raises(WindowUnread) as window:
        await RollingCards().window(_DERIVED)
    assert window.value.code == code


@pytest.mark.parametrize(
    "body",
    [
        {"id": _AID, "kind": "base"},
        {
            "id": _AID,
            "kind": "base",
            "latest_version": None,
            "links": {"versions": f"/v2/datasets/{_AID}/versions"},
            "as_input": "bad",
        },
        {
            "id": _AID,
            "kind": "base",
            "latest_version": None,
            "links": {"versions": f"/v2/datasets/{_AID}/versions"},
            "other": True,
        },
        {"id": _AID, "kind": "base", "latest_version": None, "links": {}},
        {
            "id": _AID,
            "kind": "base",
            "latest_version": {},
            "links": {"versions": f"/v2/datasets/{_AID}/versions"},
        },
        {
            "id": _AID,
            "kind": "derived",
            "latest_version": None,
            "links": {"versions": f"/v2/datasets/{_AID}/versions"},
        },
        {
            "id": _AID,
            "kind": "base",
            "definition": None,
            "latest_version": None,
            "links": {"versions": f"/v2/datasets/{_AID}/versions"},
        },
        {
            "id": "spec_" + "f" * 32,
            "kind": "base",
            "latest_version": None,
            "links": {"versions": f"/v2/datasets/{_AID}/versions"},
        },
    ],
)
async def test_malformed_or_wrong_dataset_answer_does_not_make_a_card_fixed(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]
) -> None:
    def malformed(self: _Datasets, request: httpx2.Request) -> httpx2.Response:
        return off_contract(httpx2.Response(200, json=body), reason="invalid dataset response")

    monkeypatch.setattr(_Datasets, "_answer", malformed)
    async with _served({}):
        with pytest.raises(CardWithheld) as withheld:
            await RollingCards().frame({"spec_id": _AID, "content_version": _CV})
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED


@asynccontextmanager
async def _timing_client(
    monkeypatch: pytest.MonkeyPatch,
    ref: FrameRef,
    answer: Callable[[], httpx2.Response],
) -> AsyncIterator[list[str]]:
    asked: list[str] = []
    path = f"/internal/presentation/datasets/{ref.spec_id}/versions/{ref.content_version}/reference"

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert (request.method, request.url.path, dict(request.url.params)) == (
            "GET",
            path,
            {"expand": "timing"},
        )
        assert request.headers["x-dfo-principal"] == "refresh-grant"
        asked.append(request.url.raw_path.decode())
        return answer()

    settings = DataSettings(
        dfo_apis_url="http://apis.test",
        live_refresh_principal="refresh-grant",
        v2_graph_enabled=True,
    )
    client = UpstreamClient(
        settings=settings, transport=StubTransport(reply, apis=settings.dfo_apis_url)
    )
    monkeypatch.setattr(rolling_cards, "data_client", lambda: client)
    try:
        yield asked
    finally:
        await client.aclose()


def _timing_reply(
    *,
    dataset: str = _GROWTH,
    version: str = _CV,
    periods: tuple[str, ...] = ("2019", "2022"),
    window: Mapping[str, Any] | None = None,
) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "dataset": dataset,
            "version": version,
            "timing": {"periods": list(periods), "window": window},
        },
    )


@pytest.mark.parametrize("sources", ["single", "repeated", "multiple"])
async def test_a_bare_calculation_obeys_its_fixed_inputs_window(
    monkeypatch: pytest.MonkeyPatch, sources: str
) -> None:
    fixed = {"dataset": _AID, "version": _CV}
    definition, facts = _derived(_GROW, latest="2022")
    definition["inputs"] = {"in0": fixed}
    if sources == "repeated":
        definition["inputs"]["same"] = {"version": _CV, "dataset": _AID}
    elif sources == "multiple":
        definition["inputs"]["other"] = {"dataset": _RANKED, "version": _CV}
    set_definition_store(WindowDefinitions(None, held=False))
    try:
        exact = FrameRef(spec_id=_AID, content_version=_CV)
        async with (
            _served({_GROWTH: (definition, facts)}) as public,
            _timing_client(
                monkeypatch,
                exact,
                lambda: _timing_reply(dataset=_AID, window={"kind": "range", "to": 2022}),
            ) as private,
        ):
            card = _card({"spec_id": _GROWTH}, window=_WINDOW)
            if sources == "multiple":
                assert await _admit(RollingCards(), card) == card
            else:
                with pytest.raises(CardWithheld) as refused:
                    await _admit(RollingCards(), card)
                assert refused.value.refusal["code"] == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW
            assert public.asked == [f"/v2/datasets/{_GROWTH}"]
            assert private == (
                []
                if sources == "multiple"
                else [
                    f"/internal/presentation/datasets/{_AID}/versions/{_CV}/reference?expand=timing"
                ]
            )
    finally:
        set_definition_store(None)


@pytest.mark.parametrize(
    "answer",
    [
        "ok",
        "version_unknown",
        "version_withdrawn",
        "version_replaced",
        "version_expired",
        "identity_quarantined",
        "service_unavailable",
    ],
)
async def test_saved_rolling_frame_uses_certified_exact_version_with_refresh_grant(
    answer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = FrameRef(spec_id="ops_" + "1" * 32, content_version="ocv_" + "2" * 32)
    window = {"kind": "range", "from": 2018, "to": 2022}

    def reply() -> httpx2.Response:
        if answer == "version_replaced":
            replacement = {"method": "GET", "href": f"/v2/datasets/{_GROWTH}/versions/{_CV}"}
            return off_contract(
                problem_response(answer, next=[replacement]),
                reason="the pinned saved reference operation predates version_replaced",
            )
        return _timing_reply(window=window) if answer == "ok" else problem_response(answer)

    async def unexpected_trace(*_: Any, **__: Any) -> None:
        pytest.fail("a saved ops frame does not require a local trace")

    monkeypatch.setattr(rolling_cards, "stored_version", unexpected_trace)
    async with _timing_client(monkeypatch, old, reply) as asked, _served({}) as public:
        cards = RollingCards()
        if answer == "ok":
            frame = await cards.frame(old.model_dump())
            assert frame is not None
            assert (frame.ref, frame.periods) == (old, {"2019", "2022"})
            assert await cards.window(old.model_dump()) == {
                "kind": "range",
                "start_year": 2018,
                "end_year": 2022,
            }
        else:
            with pytest.raises(CardWithheld) as withheld:
                await cards.frame(old.model_dump())
            expected = (
                HarnessCode.ROLLING_REPLAY_PENDING if answer == "service_unavailable" else answer
            )
            assert withheld.value.refusal["code"] == expected
            if answer == "version_replaced":
                assert withheld.value.refusal["retry_mode"] == RetryMode.CORRECT_AND_RETRY
        assert len(asked) == (2 if answer == "ok" else 1)
        assert public.asked == []


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("revise", [False, True], ids=["create", "revise"])
async def test_synthetic_rendering_uses_one_timing_read_per_write_and_rechecks_availability(
    closed: bool, revise: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    canonical = FrameRef(spec_id=_AID, content_version=_CV)
    rendering = frame_ref_for(
        **canonical.model_dump(), columns=("observationAbout_type",), artifact_digest="1" * 64
    )
    assert rendering != canonical
    withdrawn = False

    def reply() -> httpx2.Response:
        if withdrawn:
            return problem_response("version_withdrawn")
        return _timing_reply(
            dataset=_AID,
            periods=(),
            window={"kind": "range", "to": 2022} if closed else None,
        )

    async with _timing_client(monkeypatch, canonical, reply) as asked, _served({}) as public:
        trace = MaterialisationTrace(
            **rendering.model_dump(),
            upstream_trace={},
            v2_version=True,
            options={"columns": ["observationAbout_type"]},
            dataset_content_version=_CV,
        )
        await get_store().put(
            rendering, frame=reporter_frame({FRANCE: {"2022": 1.0}}), trace=trace, writer=""
        )
        cards = RollingCards()
        relative = {"end": {"anchor": "latest"}}
        intent = _card(rendering.model_dump())

        async def admit() -> dict[str, Any]:
            if revise:
                platform = Platform({"card_a": {"stored_intent": intent}})
                return await _admit(
                    cards, {"window": relative}, platform=platform, component_id="card_a"
                )
            return await _admit(cards, {**intent, "window": relative})

        if closed:
            with pytest.raises(CardWithheld) as withheld:
                await admit()
            assert withheld.value.refusal["code"] == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW
        else:
            assert await admit() == (
                {"window": relative} if revise else {**intent, "window": relative}
            )
        assert len(asked) == 1
        withdrawn = True
        with pytest.raises(CardWithheld) as withheld:
            await admit()
        assert withheld.value.refusal["code"] == "version_withdrawn"
        assert len(asked) == 2
        assert public.asked == []


@pytest.mark.parametrize(
    "fault", ["wrong-version", "redirect", "invalid-period", "invalid-window", "store-down"]
)
async def test_saved_timing_refuses_unverified_pair_or_facts(
    fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = FrameRef(spec_id=_AID, content_version=_CV)

    async def stored(*_: Any, **__: Any) -> FrameRef | StoreUnread:
        return StoreUnread() if fault == "store-down" else ref

    monkeypatch.setattr(rolling_cards, "stored_version", stored)

    def reply() -> httpx2.Response:
        match fault:
            case "wrong-version":
                return _timing_reply(dataset=_AID, version="cv_" + "f" * 32)
            case "redirect":
                return off_contract(
                    httpx2.Response(308, headers={"Location": "https://elsewhere.test/frames"}),
                    reason="the exact grant route cannot redirect",
                )
            case "invalid-period":
                return off_contract(_timing_reply(periods=("latest",)), reason="non-decimal period")
            case "invalid-window":
                return off_contract(
                    _timing_reply(window={"kind": "range", "to": "2022"}),
                    reason="non-integer bound",
                )
            case _:
                pytest.fail("the store failure must precede any request")

    async with _timing_client(monkeypatch, ref, reply) as asked:
        with pytest.raises(CardWithheld) as withheld:
            await RollingCards().frame(ref.model_dump())
        expected = (
            HarnessCode.ROLLING_REPLAY_PENDING
            if fault == "store-down"
            else HarnessCode.ROLLING_REPLAY_REFUSED
        )
        assert withheld.value.refusal["code"] == expected
        assert len(asked) == (0 if fault == "store-down" else 1)


async def test_saved_frame_uses_legacy_recipe_reader_when_v2_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = DataSettings(dfo_apis_url="http://apis.test", v2_graph_enabled=False)
    client = UpstreamClient(settings=settings)
    monkeypatch.setattr(rolling_cards, "data_client", lambda: client)
    old = FrameRef(spec_id="ops_" + "1" * 32, content_version="ocv_" + "2" * 32)
    seen: list[FrameRef] = []

    async def recipe(_self: RollingCards, frame: FrameRef) -> None:
        seen.append(frame)

    monkeypatch.setattr(RollingCards, "_recipe_frame", recipe)
    try:
        assert await RollingCards().frame(old.model_dump()) is None
        assert seen == [old]
    finally:
        await client.aclose()


async def test_old_spec_uses_certified_timing_without_probing_the_public_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = FrameRef(spec_id="spec_" + "1" * 32, content_version="cv_" + "2" * 32)
    async with _timing_client(monkeypatch, old, _timing_reply) as asked, _served({}) as public:
        frame = await RollingCards().frame(old.model_dump())
        assert frame is not None
        assert (frame.ref, frame.periods) == (old, {"2019", "2022"})
        assert len(asked) == 1
        assert public.asked == []


async def test_timing_does_not_start_after_the_call_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref = FrameRef(spec_id="ops_" + "1" * 32, content_version="ocv_" + "2" * 32)
    async with _timing_client(monkeypatch, ref, _timing_reply) as asked:
        with use_call_deadline(CallDeadline.after(0)), pytest.raises(CardWithheld) as withheld:
            await RollingCards().frame(ref.model_dump())
    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert asked == []
