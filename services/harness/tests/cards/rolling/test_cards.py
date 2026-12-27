"""`harness.cards.rolling.cards`: the rules every `write_component` passes, as
`RollingCards.admit` applies them, and the test for a year in a title.

Exact frames use certified timing. Bare datasets and aliases use the public dataset
document, which `_Datasets` answers.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx2
import pytest
from common.apis.client import LiveApisClient
from common.apis.errors import LiveApisError
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.materialisation.stores.holder import StoreUnread, get_store, set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline, use_call_deadline
from common.service.caller import (
    MCP_SURFACE,
)
from common.service.lifecycle import LIFECYCLE
from common.service.settings import Readers, readers
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.settings import Settings as DataSettings
from data_mcp.upstream.client import UpstreamClient
from harness.cards.rolling import cards as rolling_cards
from harness.cards.rolling.cards import (
    CardWithheld,
    RollingCards,
    WindowUnread,
    card_selection,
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
    STAT_VAR,
    VIEW,
    Platform,
    WindowDefinitions,
    Wire,
    reporter_frame,
    shared_wire,
    wire_identity,
)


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


async def test_a_bare_rolling_window_requires_an_answer_from_the_dataset_route() -> None:
    async with _served({}) as datasets:
        set_definition_store(WindowDefinitions(None, held=False))
        try:
            datasets.definition_refusal = "not_found"
            with pytest.raises(WindowUnread) as refused:
                await RollingCards(native=True).window({"spec_id": _GROWTH})
            assert refused.value.refusal["code"] == "frame_unavailable"
            datasets.definition_refusal = "dataset_unknown"
            assert await RollingCards(native=True).window({"spec_id": _GROWTH}) is None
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
    ],
)
async def test_a_bare_ops_alias_is_judged_on_the_mapped_datasets_window(
    monkeypatch: pytest.MonkeyPatch, case: str, code: str | None
) -> None:
    alias = "ops_" + "a" * 32
    canonical_path = f"/v2/datasets/{_GROWTH}"
    window = {"kind": "range", "from": 2014, "to": 2022} if case != "open" else {"kind": "all"}
    settings = DataSettings(
        api_readers=Readers(native=True), live_refresh_principal="refresh-grant"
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
            assert await _admit(RollingCards(native=True), card) == card
        else:
            with pytest.raises(CardWithheld) as withheld:
                await _admit(RollingCards(native=True), card)
            assert withheld.value.refusal["code"] == code
        expected = [f"/v2/datasets/{alias}"]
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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cards = RollingCards(native=True)
    platform = Platform()
    dataset = _DATASET_FRAME.model_dump()

    async def marked(**intent: Any) -> bool:
        admitted = await cards.admit(
            {"intent": _card(dataset, **intent)},
            read_view=platform.view,
            read_stored=platform.stored,
        )
        return admitted.stored_card is not None

    def reply() -> httpx2.Response:
        return _timing_reply(
            dataset=_DATASET_FRAME.spec_id, version=_DATASET_FRAME.content_version, periods=()
        )

    async with _timing_client(monkeypatch, _DATASET_FRAME, reply) as asked:
        assert await marked(window=_WINDOW, title="Aid, 2020-2024") is True
        assert await marked(window={"start": "2015", "end": "2020"}) is False
    assert len(asked) == 2


@pytest.mark.parametrize(
    ("window", "refused"),
    [
        pytest.param({"kind": "range", "from": 2015, "to": 2024}, True, id="closed"),
        pytest.param({"kind": "range", "from": 2015}, False, id="open-end"),
        pytest.param({"kind": "all"}, False, id="all"),
        pytest.param(None, False, id="no-definition-held"),
    ],
)
async def test_a_relative_period_is_refused_on_data_defined_to_end_at_a_stated_year(
    monkeypatch: pytest.MonkeyPatch, window: dict[str, Any] | None, refused: bool
) -> None:
    dataset = _DATASET_FRAME.model_dump()
    cards = RollingCards(native=True)
    moving = _card(dataset, window=_WINDOW)
    platform = Platform({"cmp_1": {"stored_intent": _card(dataset)}})

    def reply() -> httpx2.Response:
        return _timing_reply(
            dataset=_DATASET_FRAME.spec_id,
            version=_DATASET_FRAME.content_version,
            periods=(),
            window=window,
        )

    async with _timing_client(monkeypatch, _DATASET_FRAME, reply) as asked:
        for write, args in ((moving, {}), ({"window": _WINDOW}, {"component_id": "cmp_1"})):
            if refused:
                with pytest.raises(CardWithheld) as withheld:
                    await _admit(cards, write, platform=platform, **args)
                assert (
                    withheld.value.refusal["code"] == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW
                )
            else:
                assert await _admit(cards, write, platform=platform, **args) == write
        named = _card(dataset, window={"start": "2015", "end": "2020"})
        assert await _admit(cards, named, platform=platform) == named
    assert len(asked) == 3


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
        await RollingCards(native=True).written(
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


_DATASET_FRAME = FrameRef(spec_id="spec_" + "5" * 32, content_version="cv_" + "b" * 32)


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

    cards = RollingCards(native=True, **({} if surface is None else {"surface": surface}))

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

    cards = RollingCards(native=True)

    async with asyncio.timeout(5):
        with pytest.raises(TimeoutError):
            await cards.kept_window({"spec_id": "spec_a", "content_version": "ocv_a"}, hung)
    await asyncio.sleep(0)

    assert not cards._windows
    assert not cards._window_flights


async def _reads_nothing(*_args: Any, **_kwargs: Any) -> Any:
    raise AssertionError("a card needing no shared work read something")


async def test_a_window_read_after_the_gate_shuts_reads_nothing() -> None:
    await LIFECYCLE.close()

    with pytest.raises(WindowUnread) as unread:
        await RollingCards(native=True).kept_window(_DATASET_FRAME.model_dump(), _reads_nothing)

    assert unread.value.code == "service_unavailable"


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
        api_readers=Readers(native=True),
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
                assert await _admit(RollingCards(native=True), card) == card
            else:
                with pytest.raises(CardWithheld) as refused:
                    await _admit(RollingCards(native=True), card)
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
        cards = RollingCards(native=True)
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
        cards = RollingCards(native=True)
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
            await RollingCards(native=True).frame(ref.model_dump())
        expected = (
            HarnessCode.ROLLING_REPLAY_PENDING
            if fault == "store-down"
            else HarnessCode.ROLLING_REPLAY_REFUSED
        )
        assert withheld.value.refusal["code"] == expected
        assert len(asked) == (0 if fault == "store-down" else 1)


async def test_old_spec_uses_certified_timing_without_probing_the_public_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = FrameRef(spec_id="spec_" + "1" * 32, content_version="cv_" + "2" * 32)
    readers.set(Readers(native=True))
    cards = RollingCards()
    readers.set(Readers(native=False))
    async with _timing_client(monkeypatch, old, _timing_reply) as asked, _served({}) as public:
        frame = await cards.frame(old.model_dump())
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
            await RollingCards(native=True).frame(ref.model_dump())
    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert asked == []
