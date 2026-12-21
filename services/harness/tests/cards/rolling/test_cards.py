"""`harness.cards.rolling.cards`: the rules every `write_component` passes, as
`RollingCards.admit` applies them, and the test for a year in a title.

The frames, recipes and anchors are those dfo-apis' analysis runner computed,
replayed from its recorded answers (`conftest.runner`). `Scene`
(`test_recipe_replay.py`) mints the roots into an in-memory store, with apis as
`FakeApis`, and `RollingCards` reads each frame's recipe from the runner. One reporter of three holds 2023, so the
latest year over all three is 2022 and the latest year over that reporter alone
is 2023.
"""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import gc
import hashlib
import json
import logging
import weakref
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from analysis_mcp.runner import verbs
from analysis_mcp.runner.derived import DerivedUnread
from common.apis.client import LiveApisClient
from common.materialisation.frame_name import frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import (
    DEFAULT_MINT_OPTIONS,
    MintRecord,
    read_mint_record,
)
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.materialisation.records.record_verdict import RecordVerdict, Verdict
from common.materialisation.store import FrameExpired
from common.mcp.refusal import RetryMode
from common.service.call_limit import CallDeadline, use_call_deadline
from common.service.caller import (
    MCP_SURFACE,
    conversation_caller,
    current_caller,
    current_turn,
    set_supplied_caller,
    set_supplied_turn,
)
from common.service.lifecycle import LIFECYCLE
from common.telemetry import tracing as telemetry
from common.telemetry.tracing import record_event, turn_segment
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.get_data.version_path import RootRead, VersionPending
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.run.anchor import latest_period
from dfo_analysis_engine.run.calls import admit
from dfo_analysis_engine.spec.op_spec import Populations
from dfo_analysis_engine.spec.rolling import anchor_key, anchor_populations
from dfo_frame_grammar import Frame
from fastmcp.tools import ToolResult
from harness.cards.frames import derived as derived_frames
from harness.cards.rolling import cards as rolling_cards
from harness.cards.rolling.cards import (
    CARD_REPLAY_DEADLINE_S,
    KEPT_FOR_S,
    WITHHELD_FOR_S,
    CardWithheld,
    RollingCards,
    WindowUnread,
    card_selection,
    frame_periods,
    title_refusal,
    written_title_refusal,
)
from harness.cards.rolling.recipe_replay import (
    BUSY_RETRY_AFTER_S,
    RESUME_RETRY_AFTER_S,
    Pending,
    Refused,
    Replayed,
)
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.pipeline.surface.context import (
    current_caller_turn,
    current_conversation_id,
    current_turn_id,
)
from harness.pipeline.surface.parent import CallerTurn
from harness.pipeline.surface.tool_surface import current_spec_uses
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import TypeAdapter
from testkit.clock import FakeClock
from testkit.stub_transport import StubTransport
from testkit.v2_contract import problem_response

from ...support.cards.recipe_replay import (
    BESIDE,
    SHARED_WIRE,
    Scene,
    Wire,
    shared_wire,
    wire_identity,
)
from ...support.cards.rolling_cards import (
    BRITAIN,
    FRANCE,
    VIEW,
    Platform,
    Replays,
    WindowDefinitions,
    apis_definitions,
    one_reporter_ahead,
)
from ...support.replay_support import (
    OPTIONS,
    REPORTERS,
    SPEC,
    STAT_VAR,
    reporter_rows,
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
    cards = RollingCards(replay=None)

    frame = await cards.frame(rolling.model_dump())

    assert frame is not None
    assert (frame.ref, frame.populations) == (rolling, EVERY_SERIES)
    assert frame.recipe["anchor"] == recipe["anchor"]
    assert frame.recipe["anchor"]["period"] == "2022"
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
    cards = RollingCards(replay=None)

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
    replays = Replays(scene)
    card = _card(ref.model_dump(), select={"reporter": list(REPORTERS), "stat_var": STAT_VAR})

    assert await _admit(RollingCards(replay=replays), card) == card
    assert replays.populations == []
    assert scene.dataset.minted == []


async def test_cards_drawing_the_same_other_series_share_one_replay(scene: Scene) -> None:
    ref, _ = await scene.rolling()
    replays = Replays(scene)
    cards = RollingCards(replay=replays)
    platform = Platform()
    scene.tools.calls.clear()

    first = await cards.admit(
        {"intent": _card(ref.model_dump(), select={"reporter": FRANCE, "stat_var": STAT_VAR})},
        read_view=platform.view,
        read_stored=platform.stored,
    )
    second = await _admit(
        cards, _card(ref.model_dump(), type="table", select={"reporter": [FRANCE]})
    )

    moved = first.args["intent"]["frame_ref"]
    assert first.replayed_from == ref.model_dump()
    assert moved == second["frame_ref"] != ref.model_dump()
    # Only the frame changes: the card keeps its select, title and type.
    assert {**first.args["intent"], "frame_ref": ref.model_dump()} == _card(
        ref.model_dump(), select={"reporter": FRANCE, "stat_var": STAT_VAR}
    )
    assert replays.populations == [[{"spec_id": SPEC, "bindings": {"reporter": [FRANCE]}}]]
    # One replay: one mint of the root, one resolution, one run of the rolling step.
    assert len(scene.dataset.minted) == 1
    assert scene.tools.names == ["resolve_anchor", "growth"]
    replayed = await cards.frame(moved)
    assert replayed is not None
    assert replayed.populations == replays.populations[0]
    # France alone holds 2023, so its card's window ends a year after the frame's.
    assert replayed.recipe["anchor"]["period"] == "2023"
    growth = scene.tools.arguments("growth")
    assert (growth["window_start"], growth["window_end"]) == ("2020", "2023")
    # A card already on the replayed frame, drawing its series, stays there.
    assert await _admit(cards, _card(moved, select={"reporter": FRANCE})) == _card(
        moved, select={"reporter": FRANCE}
    )
    assert len(replays.populations) == 1
    # Its root is read from the store under the pair the recipe names, with no mint.
    assert len(scene.dataset.minted) == 1


_DIGEST = "sha256:" + "d" * 64
_REPLAYED = FrameRef(spec_id="ops_" + "e" * 32, content_version="ocv_" + "e" * 32)


class _ReplayedOnce:
    """A replay that keeps the populations and root mints it is given and gives
    `_REPLAYED`."""

    def __init__(self) -> None:
        self.populations: list[Sequence[Mapping[str, Any]]] = []
        self.minted: list[Sequence[RootRead | None]] = []

    async def __call__(
        self,
        recipe: Mapping[str, Any],
        *,
        deadline: CallDeadline,
        surface: str,
        populations: Sequence[Mapping[str, Any]],
        minted: Sequence[RootRead | None],
    ) -> Replayed | Pending | Refused:
        del recipe, deadline, surface
        self.populations.append(populations)
        self.minted.append(minted)
        return Replayed(frame=_REPLAYED, recipe={})


def _renamed_roots(value: Any, *, renamed: Mapping[str, Any], to: Mapping[str, Any]) -> Any:
    """`value` with every root node's `frame` that is `renamed` set to `to`."""
    if isinstance(value, Mapping):
        if "root" in value and value.get("frame") == renamed:
            return {**value, "frame": dict(to)}
        return {key: _renamed_roots(item, renamed=renamed, to=to) for key, item in value.items()}
    if isinstance(value, list):
        return [_renamed_roots(item, renamed=renamed, to=to) for item in value]
    return value


_SUMMED = OPTIONS | {"groupby": {"by": ["reporter"], "op": "sum"}}


async def _runner_named(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, options: Mapping[str, Any]
) -> tuple[FrameRef, dict[str, Any], dict[str, Any]]:
    """A rolling frame over one root read with `options`, its recipe as dfo-apis'
    analysis runner stores it: the root under a pair of the runner's own, which
    names no file digest. data-mcp registers a rendering other than the default
    under a pair naming the digest of the file it read, so the store holds no
    frame under the runner's pair. Returns the frame, its root as data-mcp
    recorded it, and the runner's pair for the root."""
    scene.dataset.artifact_digest = _DIGEST
    ref, stored = await scene.rolling()
    (root,) = stored["roots"]
    runner_named = frame_ref_for(
        spec_id=SPEC,
        content_version=root["dataset"]["content_version"],
        columns=tuple(options.get("columns") or ()),
        groupby=options.get("groupby"),
    ).model_dump()
    recipe = _renamed_roots(stored, renamed=root["frame"], to=runner_named)
    recipe["roots"] = [
        {
            "schema_version": 1,
            "frame": runner_named,
            "dataset": root["dataset"],
            "options": dict(options),
            "scope": {},
        }
    ]

    async def runner_recipe(frame: FrameRef) -> dict[str, Any]:
        if frame != ref:
            raise DerivedUnread(code="snapshot_not_found", retryable=False, detail="unserved")
        return copy.deepcopy(recipe)

    monkeypatch.setattr(rolling_cards, "_recipe_of", runner_recipe)
    # Control: the store holds no frame under the runner's pair.
    assert await scene.store.open(FrameRef.model_validate(runner_named)) is None
    return ref, root, runner_named


@pytest.mark.parametrize(
    "options", [_SUMMED, OPTIONS | {"columns": ["sector"]}], ids=["summed", "with-columns"]
)
async def test_a_root_the_store_holds_under_another_pair_is_read_through_its_record(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, options: dict[str, Any]
) -> None:
    """The root's columns are read from the frame its record mints, and the replay
    is handed that mint."""
    ref, root, runner_named = await _runner_named(scene, monkeypatch, options)
    replays = _ReplayedOnce()

    moved = await _admit(
        RollingCards(replay=replays, mint_root=scene.dataset),
        _card(ref.model_dump(), select={"reporter": [FRANCE]}),
    )

    assert moved["frame_ref"] == _REPLAYED.model_dump()
    assert replays.populations == [[{"spec_id": SPEC, "bindings": {"reporter": [FRANCE]}}]]
    (minted,) = scene.dataset.minted
    assert (minted.dataset.model_dump(), minted.options) == (root["dataset"], options)
    # The replay is handed that mint, under the pair the store holds the root under.
    ((given,),) = replays.minted
    assert given is not None
    assert given.frame.model_dump() != runner_named
    assert await scene.store.open(given.frame) is not None


async def test_cards_written_side_by_side_on_a_new_frame_share_one_root_mint(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """data-mcp refuses a second identical mint while the first runs, so two cards
    of one executor wave must not each mint the root to read its columns."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    replays = _ReplayedOnce()
    sent: list[MintRecord] = []
    gate = asyncio.Event()

    async def gated(record: MintRecord, *, deadline: CallDeadline) -> Any:
        sent.append(record)
        await gate.wait()
        return await scene.dataset(record, deadline=deadline)

    cards = RollingCards(replay=replays, mint_root=gated)
    select = {"reporter": [FRANCE]}
    writes = [
        asyncio.create_task(_admit(cards, _card(ref.model_dump(), type=kind, select=select)))
        for kind in ("bar_chart", "table")
    ]
    # Both writes reach the column read before the mint answers.
    for _ in range(20):
        await asyncio.sleep(0)
    gate.set()
    moved = await asyncio.gather(*writes)

    assert len(sent) == 1
    assert [card["frame_ref"] for card in moved] == [_REPLAYED.model_dump()] * 2
    assert len(replays.populations) == 1


async def test_the_root_mints_and_the_replay_share_one_deadline(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow mint leaves the replay the rest of the card's deadline, so the card's
    worst case is one deadline and one hard stop, however many roots it mints."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    clock = FakeClock()
    left: list[float] = []

    async def slow(record: MintRecord, *, deadline: CallDeadline) -> Any:
        left.append(deadline.remaining())
        clock.now += 30.0
        return await scene.dataset(record, deadline=deadline)

    class Timed(_ReplayedOnce):
        async def __call__(self, recipe: Any, *, deadline: CallDeadline, **rest: Any) -> Any:
            left.append(deadline.remaining())
            return await super().__call__(recipe, deadline=deadline, **rest)

    cards = RollingCards(replay=Timed(), mint_root=slow, clock=clock)

    await _admit(cards, _card(ref.model_dump(), select={"reporter": [FRANCE]}))

    assert left == [CARD_REPLAY_DEADLINE_S, CARD_REPLAY_DEADLINE_S - 30.0]


async def test_a_card_that_stops_waiting_on_a_replay_holds_its_series(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replay past its hard stop ends at the instant its card stops waiting on it,
    and the series is held for `WITHHELD_FOR_S` whichever of the two fires first."""
    monkeypatch.setattr(rolling_cards, "_HARD_STOP_GRACE_S", 0.02)
    ref, _ = await scene.rolling()
    entered: list[Sequence[Mapping[str, Any]]] = []
    ended = asyncio.Event()

    async def hung(recipe: Any, *, populations: Any, **_: Any) -> Any:
        entered.append(populations)
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()

    clock = FakeClock()
    cards = RollingCards(replay=hung, deadline_s=0.02, clock=clock)
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})

    with pytest.raises(CardWithheld) as first:
        await _admit(cards, card)
    assert first.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    # The replay has ended at its own hard stop, so a new card would start another.
    await asyncio.wait_for(ended.wait(), timeout=5.0)
    # Its task finishes, and leaves the map of replays in flight, a few steps later.
    for _ in range(5):
        await asyncio.sleep(0)
    with pytest.raises(CardWithheld):
        await _admit(cards, card)
    assert len(entered) == 1
    clock.now = WITHHELD_FOR_S
    with pytest.raises(CardWithheld):
        await _admit(cards, card)
    assert len(entered) == 2


async def test_a_root_mint_refused_for_good_holds_every_card_on_the_frame(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No card on the frame sends the refused mint again until the hold lapses."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    sent: list[MintRecord] = []

    async def refused(record: MintRecord, *, deadline: CallDeadline) -> ToolResult:
        del deadline
        sent.append(record)
        return ToolResult(
            content="gone",
            structured_content={
                "code": "definition_not_held",
                "retry_mode": "correct_and_retry",
                "message": "the definition is not held",
            },
        )

    clock = FakeClock()
    cards = RollingCards(replay=_ReplayedOnce(), mint_root=refused, clock=clock)
    select = {"reporter": [FRANCE]}

    for kind in ("bar_chart", "table", "line_chart"):
        if kind == "line_chart":
            clock.now = WITHHELD_FOR_S
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, _card(ref.model_dump(), type=kind, select=select))
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED
        assert len(sent) == (1 if kind != "line_chart" else 2)


async def test_a_root_evicted_between_its_mint_and_its_read_is_pending(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next card mints the root again, as a replay does after such an eviction."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    evicted = FrameRef(spec_id=SPEC, content_version="cv_" + "0" * 32)

    async def evicting(record: MintRecord, *, deadline: CallDeadline) -> Any:
        minted = await scene.dataset(record, deadline=deadline)
        assert isinstance(minted, RootRead)
        return dataclasses.replace(minted, frame=evicted)

    cards = RollingCards(replay=_ReplayedOnce(), mint_root=evicting)
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})

    for _ in range(2):
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, card)
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert len(scene.dataset.minted) == 2


async def test_a_cold_read_sends_the_mint_of_every_root_before_it_is_pending(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A queued mint of the first root leaves the second root's mint to be sent on
    the same read, so one card queues every root the frame needs."""
    ref, root, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    runner_recipe = rolling_cards._recipe_of

    async def two_roots(frame: FrameRef) -> dict[str, Any]:
        recipe = await runner_recipe(frame)
        (first,) = recipe["roots"]
        recipe["roots"] = [first, {**first, "options": OPTIONS | {"columns": ["sector"]}}]
        # The rolling step reads the second root through a second frame slot.
        step = recipe["tree"]
        step["op_spec"]["parameters"]["right_frame_ref"] = None
        step["inputs"]["right_frame_ref"] = {**step["inputs"]["frame_ref"], "root": 1}
        return recipe

    monkeypatch.setattr(rolling_cards, "_recipe_of", two_roots)
    sent: list[MintRecord] = []

    async def queued(record: MintRecord, *, deadline: CallDeadline) -> VersionPending:
        del deadline
        sent.append(record)
        return VersionPending(
            job_id="job_" + str(len(sent)) * 26, status="queued", retry_after_s=1.5
        )

    cards = RollingCards(replay=_ReplayedOnce(), mint_root=queued)

    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, _card(ref.model_dump(), select={"reporter": [FRANCE]}))

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert [record.options for record in sent] == [_SUMMED, OPTIONS | {"columns": ["sector"]}]
    assert {record.dataset.spec_id for record in sent} == {root["dataset"]["spec_id"]}


async def _left_waiting(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, outcome: Replayed | Refused
) -> tuple[RollingCards, dict[str, Any], _ReplayedOnce, asyncio.Event]:
    """Cards whose first card stops waiting on its replay at the card's hard stop.
    The root mint takes 50 ms of the card's 100 ms, so the replay's own hard stop
    falls 50 ms after the card's. The replay gives `outcome` once the gate opens."""
    monkeypatch.setattr(rolling_cards, "_HARD_STOP_GRACE_S", 0.05)
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)

    async def slow(record: MintRecord, *, deadline: CallDeadline) -> Any:
        await asyncio.sleep(0.05)
        return await scene.dataset(record, deadline=deadline)

    gate = asyncio.Event()

    class Gated(_ReplayedOnce):
        async def __call__(self, recipe: Any, **rest: Any) -> Any:
            await gate.wait()
            await super().__call__(recipe, **rest)
            return outcome

    replays = Gated()
    cards = RollingCards(replay=replays, mint_root=slow, deadline_s=0.05, clock=FakeClock())
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})
    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, card)
    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    return cards, card, replays, gate


async def test_a_replay_that_ends_after_its_card_stopped_waiting_is_kept(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The next card of the series is written on the frame the replay gave, with
    no replay of its own and no wait on the stopped card's hold."""
    cards, card, replays, gate = await _left_waiting(
        scene, monkeypatch, Replayed(frame=_REPLAYED, recipe={})
    )
    gate.set()
    for _ in range(10):
        await asyncio.sleep(0)

    assert (await _admit(cards, card))["frame_ref"] == _REPLAYED.model_dump()
    assert len(replays.populations) == 1


async def test_a_replay_refused_after_its_card_stopped_waiting_leaves_no_unread_exception(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()
    unretrieved: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _, context: unretrieved.append(context))
    try:
        _, _, replays, gate = await _left_waiting(
            scene, monkeypatch, Refused(code="anchor_unresolved", detail="none", stage="anchor")
        )
        gate.set()
        for _ in range(10):
            await asyncio.sleep(0)
        assert len(replays.populations) == 1
        gc.collect()
    finally:
        loop.set_exception_handler(None)

    assert unretrieved == []


async def test_a_root_read_past_its_hard_stop_holds_every_card_on_the_frame(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No card on the frame sends the same mint and waits out its hard stop again
    until the hold lapses."""
    monkeypatch.setattr(rolling_cards, "_HARD_STOP_GRACE_S", 0.02)
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    sent: list[MintRecord] = []

    async def hung(record: MintRecord, *, deadline: CallDeadline) -> Any:
        del deadline
        sent.append(record)
        await asyncio.Event().wait()

    clock = FakeClock()
    cards = RollingCards(replay=_ReplayedOnce(), mint_root=hung, deadline_s=0.02, clock=clock)
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})

    for now, mints in ((0.0, 1), (0.0, 1), (WITHHELD_FOR_S, 2)):
        clock.now = now
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, card)
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
        assert len(sent) == mints
        # The read in flight ends at its own hard stop.
        await asyncio.sleep(0.05)


async def test_a_card_with_no_replayer_sends_no_root_mint(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    sent: list[MintRecord] = []

    async def counted(record: MintRecord, *, deadline: CallDeadline) -> Any:
        sent.append(record)
        return await scene.dataset(record, deadline=deadline)

    cards = RollingCards(replay=None, mint_root=counted)

    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, _card(ref.model_dump(), select={"reporter": [FRANCE]}))

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_NOT_CONFIGURED
    assert sent == []


@pytest.mark.parametrize(
    ("unmintable", "code"),
    [
        pytest.param(
            {"roots": [{"rendering_shared": True}]},
            HarnessCode.ROLLING_REPLAY_REFUSED,
            id="rendering-shared-root",
        ),
        pytest.param(
            {"schema_version": 1}, HarnessCode.ROLLING_REPLAY_PENDING, id="unmigrated-recipe"
        ),
    ],
)
async def test_a_root_the_replay_refuses_before_its_mint_is_not_minted_for_its_columns(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, unmintable: Mapping[str, Any], code: str
) -> None:
    """The column read mints a root only where the replay would: a recipe the
    replay refuses before any mint withholds the card as its replay would, with
    no mint sent."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    recipe = await rolling_cards._recipe_of(ref)
    if "roots" in unmintable:
        recipe["roots"] = [{**recipe["roots"][0], **unmintable["roots"][0]}]
    else:
        recipe.update(unmintable)

    async def stored_recipe(frame: FrameRef) -> dict[str, Any]:
        del frame
        return copy.deepcopy(recipe)

    monkeypatch.setattr(rolling_cards, "_recipe_of", stored_recipe)
    sent: list[MintRecord] = []

    async def counted(record: MintRecord, *, deadline: CallDeadline) -> Any:
        sent.append(record)
        return await scene.dataset(record, deadline=deadline)

    replays = _ReplayedOnce()
    cards = RollingCards(replay=replays, mint_root=counted)

    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, _card(ref.model_dump(), select={"reporter": [FRANCE]}))

    assert withheld.value.refusal["code"] == code
    assert sent == []
    assert replays.populations == []


@pytest.mark.parametrize(
    ("moved", "code", "mints"),
    [
        pytest.param("spec_id", HarnessCode.ROLLING_REPLAY_REFUSED, 1, id="another-dataset"),
        pytest.param("content_version", None, 2, id="another-version"),
    ],
)
async def test_a_root_minted_under_another_identity_keeps_no_columns(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, moved: str, code: str | None, mints: int
) -> None:
    """A mint naming another dataset is refused, as a replay refuses it
    (`root_dataset_changed`), and the cards on the frame are held. A mint of
    another version is read for the card in hand and its names are not kept, so
    the next card mints the root again."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    sent: list[MintRecord] = []
    other = {"spec_id": "spec_" + "f" * 32, "content_version": "cv_" + "f" * 32}

    async def moving(record: MintRecord, *, deadline: CallDeadline) -> Any:
        sent.append(record)
        minted = await scene.dataset(record, deadline=deadline)
        assert isinstance(minted, RootRead)
        dataset = minted.dataset.model_copy(update={moved: other[moved]})
        return dataclasses.replace(minted, dataset=dataset)

    cards = RollingCards(replay=_ReplayedOnce(), mint_root=moving)
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})

    for _ in range(2):
        if code is None:
            assert (await _admit(cards, card))["frame_ref"] == _REPLAYED.model_dump()
            continue
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, card)
        assert withheld.value.refusal["code"] == code
    assert len(sent) == mints


def _values_from(start: float) -> dict[str, dict[str, float]]:
    """Each reporter's values from 2019 to 2023, rising from a multiple of `start`."""
    return {
        reporter: yearly(range(2019, 2024), start=start * (index + 1))
        for index, reporter in enumerate(REPORTERS)
    }


class _ReplayedPerRoot:
    """A replay that gives a frame of its own for each version of the root it is
    handed minted, as dfo-apis' runner gives another frame for other data."""

    def __init__(self) -> None:
        self.versions: list[str] = []

    async def __call__(
        self,
        recipe: Mapping[str, Any],
        *,
        deadline: CallDeadline,
        surface: str,
        populations: Sequence[Mapping[str, Any]],
        minted: Sequence[RootRead | None],
    ) -> Replayed | Pending | Refused:
        del recipe, deadline, surface, populations
        (root,) = minted
        assert root is not None
        version = root.dataset.content_version
        self.versions.append(version)
        digit = "0123456789abcdef"[len(self.versions)]
        return Replayed(
            frame=FrameRef(spec_id="ops_" + digit * 32, content_version="ocv_" + version[-32:]),
            recipe={},
        )


async def test_a_card_whose_root_mints_another_version_is_not_served_an_earlier_replay(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each card on a frame whose dataset has moved on mints its root again, and
    is written on the replay over the version that mint gave."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    replays = _ReplayedPerRoot()
    cards = RollingCards(replay=replays, mint_root=scene.dataset)
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})

    written: list[Mapping[str, Any]] = []
    for start in (150.0, 170.0):
        scene.dataset.move(_values_from(start))
        written.append((await _admit(cards, card))["frame_ref"])

    assert len(scene.dataset.minted) == 2
    assert len(set(replays.versions)) == 2
    assert written[0] != written[1]
    assert written[1]["content_version"].endswith(replays.versions[1][-32:])


class _MintingReplay:
    """A replay that mints the recipe's one root at the dataset's version, unless the
    card minted it for its columns, and gives a frame of its own for each populations
    and version, naming the version it read as dfo-apis' replay does
    (`Replayed.roots`)."""

    def __init__(self, scene: Scene) -> None:
        self._scene = scene
        self.versions: list[str] = []

    async def __call__(
        self,
        recipe: Mapping[str, Any],
        *,
        deadline: CallDeadline,
        surface: str,
        populations: Sequence[Mapping[str, Any]],
        minted: Sequence[RootRead | None],
    ) -> Replayed | Pending | Refused:
        del surface
        (given,) = minted or [None]
        root = given or await self._scene.dataset(
            read_mint_record(recipe["roots"][0]), deadline=deadline
        )
        assert isinstance(root, RootRead)
        self.versions.append(root.dataset.content_version)
        series = hashlib.md5(json.dumps(populations, sort_keys=True).encode()).hexdigest()
        frame = FrameRef(
            spec_id="ops_" + series, content_version="ocv_" + root.dataset.content_version[-32:]
        )
        return Replayed(frame=frame, recipe={}, roots=(root.dataset,))


def _read_at(frame_ref: Mapping[str, Any], version: str) -> bool:
    """Whether `_MintingReplay` gave `frame_ref` over the dataset version `version`."""
    return frame_ref["content_version"] == "ocv_" + version[-32:]


async def test_a_card_is_drawn_on_a_moved_dataset_once_its_kept_replay_lapses(
    scene: Scene,
) -> None:
    """A card's replay at the dataset's first version serves the cards of its series
    for `KEPT_FOR_S`, though the dataset moves meanwhile, and the first card after
    it replays over the new version, which then serves the next card."""
    ref, _ = await scene.rolling()
    replays = _MintingReplay(scene)
    clock = FakeClock()
    cards = RollingCards(replay=replays, clock=clock)
    card = _card(ref.model_dump(), select={"reporter": FRANCE})
    first_version = scene.dataset.content_version
    first = (await _admit(cards, card))["frame_ref"]
    scene.dataset.move(_values_from(150.0))

    clock.now = KEPT_FOR_S - 1
    assert (await _admit(cards, card))["frame_ref"] == first
    clock.now = KEPT_FOR_S
    moved = (await _admit(cards, card))["frame_ref"]
    assert (await _admit(cards, card))["frame_ref"] == moved

    assert replays.versions == [first_version, scene.dataset.content_version]
    assert _read_at(first, first_version)
    assert _read_at(moved, scene.dataset.content_version)


async def test_a_replay_over_a_moved_dataset_is_kept_under_the_version_it_read(
    scene: Scene,
) -> None:
    """Once any replay of the frame reads the dataset's new version, a card whose
    series were replayed at the first version is replayed again over the new one,
    so a frame of the new version is never served as one of the first, nor one of
    the first once the new version is known."""
    ref, _ = await scene.rolling()
    replays = _MintingReplay(scene)
    clock = FakeClock()
    cards = RollingCards(replay=replays, clock=clock)
    france = _card(ref.model_dump(), select={"reporter": FRANCE})
    first_version = scene.dataset.content_version
    first = (await _admit(cards, france))["frame_ref"]
    scene.dataset.move(_values_from(150.0))

    clock.now = 1.0
    britain = await _admit(cards, _card(ref.model_dump(), select={"reporter": BRITAIN}))
    moved = (await _admit(cards, france))["frame_ref"]

    version = scene.dataset.content_version
    assert replays.versions == [first_version, version, version]
    assert _read_at(first, first_version)
    assert _read_at(britain["frame_ref"], version)
    assert _read_at(moved, version)


def _upstream_changed() -> ToolResult:
    return ToolResult(
        content="moved",
        structured_content={
            "code": "upstream_version_changed",
            "retry_mode": "refresh_then_retry",
            "message": "the dataset moved between the mint and its read",
        },
    )


async def test_a_root_whose_dataset_moved_during_its_mint_is_minted_once_more(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mint refused `upstream_version_changed` is sent again at once, as a replay
    is, and the card is written on the second mint with no hold."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    scene.dataset.answers = [_upstream_changed()]
    cards = RollingCards(replay=_ReplayedOnce(), mint_root=scene.dataset, clock=FakeClock())
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})

    assert (await _admit(cards, card))["frame_ref"] == _REPLAYED.model_dump()
    assert len(scene.dataset.minted) == 2
    # Nothing is held: the next card on the frame is written too.
    assert (await _admit(cards, card))["frame_ref"] == _REPLAYED.model_dump()


async def test_a_moved_dataset_that_names_a_wait_is_not_minted_again_at_once(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    waits = {
        "code": "upstream_version_changed",
        "retry_mode": "retry_after_delay",
        "retry_after_s": 30.0,
        "message": "the dataset moved between the mint and its read",
    }
    scene.dataset.answers = [ToolResult(content="moved", structured_content=waits)]
    cards = RollingCards(replay=_ReplayedOnce(), mint_root=scene.dataset, clock=FakeClock())

    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, _card(ref.model_dump(), select={"reporter": [FRANCE]}))

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert len(scene.dataset.minted) == 1


async def test_a_root_whose_dataset_moves_on_every_mint_holds_its_frame_for_a_short_wait(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once the retry is used up the frame is held for the wait a replay that ends
    the same way names, which is far shorter than the hold of a refusal."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    scene.dataset.answers = [_upstream_changed(), _upstream_changed()]
    clock = FakeClock()
    cards = RollingCards(replay=_ReplayedOnce(), mint_root=scene.dataset, clock=clock)
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})

    for _ in range(2):
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, card)
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
        assert len(scene.dataset.minted) == 2
    clock.now = BUSY_RETRY_AFTER_S
    assert (await _admit(cards, card))["frame_ref"] == _REPLAYED.model_dump()
    assert len(scene.dataset.minted) == 3


async def _unrecorded_root(scene: Scene) -> tuple[FrameRef, dict[str, Any]]:
    """A rolling frame whose root the store holds under the recipe's pair, and
    whose root states no `options`, so it is no mint record."""
    ref, recipe = await scene.rolling()
    (root,) = recipe["roots"]
    del root["options"]
    return ref, recipe


async def _unreadable_anchor_root(scene: Scene) -> tuple[FrameRef, dict[str, Any]]:
    """A rolling frame whose recipe names a second root, among the roots its
    anchor was read over alone, that the store does not hold and that is no
    mint record. No rolling period is taken over it, so no card reads its
    columns."""
    ref, recipe = await scene.rolling()
    (root,) = recipe["roots"]
    unheld = {"spec_id": BESIDE, "content_version": "cv_" + "0" * 32}
    recipe["roots"].append({"frame": unheld, "dataset": unheld})
    recipe["tree"]["anchor_roots"] = [
        {"frame": root["frame"], "root": 0},
        {"frame": unheld, "root": 1},
    ]
    return ref, recipe


@pytest.mark.parametrize("arrange", [_unrecorded_root, _unreadable_anchor_root])
async def test_a_root_is_read_as_a_mint_record_only_when_a_card_needs_it_minted(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, arrange: Any
) -> None:
    ref, recipe = await arrange(scene)

    async def stored_recipe(frame: FrameRef) -> dict[str, Any]:
        if frame != ref:
            raise DerivedUnread(code="snapshot_not_found", retryable=False, detail="unserved")
        return copy.deepcopy(recipe)

    monkeypatch.setattr(rolling_cards, "_recipe_of", stored_recipe)
    replays = _ReplayedOnce()

    moved = await _admit(
        RollingCards(replay=replays, mint_root=scene.dataset),
        _card(ref.model_dump(), select={"reporter": [FRANCE]}),
    )

    assert moved["frame_ref"] == _REPLAYED.model_dump()
    assert scene.dataset.minted == []
    # One entry for each root, in the recipe's order.
    assert replays.minted == [[None] * len(recipe["roots"])]


async def test_a_root_past_the_stores_retention_is_minted_again_for_its_columns(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A root frame aged out of the store is missing as one never held is, and the
    mint registers it again."""
    ref, stored = await scene.rolling()

    async def stored_recipe(frame: FrameRef) -> dict[str, Any]:
        if frame != ref:
            raise DerivedUnread(code="snapshot_not_found", retryable=False, detail="unserved")
        return copy.deepcopy(stored)

    monkeypatch.setattr(rolling_cards, "_recipe_of", stored_recipe)
    later = datetime.now(UTC) + timedelta(days=31)
    monkeypatch.setattr(scene.store, "_now", lambda: later)
    (root,) = stored["roots"]
    # Control: the store reports the root frame expired.
    with pytest.raises(FrameExpired):
        await scene.store.open(FrameRef.model_validate(root["frame"]))
    replays = _ReplayedOnce()

    moved = await _admit(
        RollingCards(replay=replays, mint_root=scene.dataset),
        _card(ref.model_dump(), select={"reporter": [FRANCE]}),
    )

    assert moved["frame_ref"] == _REPLAYED.model_dump()
    assert len(scene.dataset.minted) == 1
    ((given,),) = replays.minted
    assert given is not None
    assert given.frame.model_dump() == root["frame"]


async def test_a_replay_a_conversation_starts_names_neither_its_caller_nor_its_turn(
    scene: Scene,
) -> None:
    """Another conversation's card may join the replay, so its dfo-apis calls and
    the harness's child calls alike name no conversation and no turn. They name
    the Studio surface to the child servers and on dfo-apis reads, and nothing on
    dfo-apis writes."""
    ref, _ = await scene.rolling()
    replays = Replays(scene)
    seen: list[tuple[str | None, str | None, CallerTurn, Wire]] = []
    scene.tools.after = lambda _name: seen.append(
        (current_caller(), current_turn(), current_caller_turn(), wire_identity())
    )
    caller, turn = conversation_caller("user-1/conv-a"), "tr_" + "1" * 16
    current_conversation_id.set("user-1/conv-a")
    current_turn_id.set(turn)
    set_supplied_caller(caller)
    set_supplied_turn(turn)
    # Control: the card is admitted inside conversation A's turn.
    assert (current_caller(), current_turn(), current_caller_turn()) == (
        caller,
        turn,
        CallerTurn(caller, turn),
    )

    await _admit(
        RollingCards(replay=replays),
        _card(ref.model_dump(), select={"reporter": [FRANCE]}),
    )

    assert len(replays.populations) == 1
    assert replays.surfaces == ["studio"]
    assert seen
    assert set(seen) == {(None, None, CallerTurn(None, None, "studio"), SHARED_WIRE)}


async def test_a_replay_a_conversation_starts_records_nothing_on_its_turns_trace(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another conversation's card may join the replay, so the replay runs
    outside the starting turn's trace: no span is current in it, an event it
    records lands on no span of that turn, and its fetches reach no turn's
    spec-use sink."""
    ref, _ = await scene.rolling()
    replays = Replays(scene)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel_trace, "_TRACER_PROVIDER", provider)
    monkeypatch.setattr(telemetry, "_backend", "otel")
    current: list[bool] = []
    sinks: list[object] = []

    def probe(_name: str) -> None:
        current.append(otel_trace.get_current_span().get_span_context().is_valid)
        sinks.append(current_spec_uses.get())
        record_event("replay.probe", level="DEFAULT")

    scene.tools.after = probe
    token = current_spec_uses.set(lambda use, spec_id: None)
    with turn_segment("tr_" + "1" * 16):
        # Control: inside conversation A's turn an event lands on its segment.
        record_event("turn.probe", level="DEFAULT")
        assert current_spec_uses.get() is not None
        await _admit(
            RollingCards(replay=replays),
            _card(ref.model_dump(), select={"reporter": [FRANCE]}),
        )

    current_spec_uses.reset(token)
    assert current
    assert set(current) == {False}
    assert set(sinks) == {None}
    (segment,) = exporter.get_finished_spans()
    assert [event.name for event in segment.events] == ["turn.probe"]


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
    cards = RollingCards(replay=None)

    moving = await cards.frame(both_roll.model_dump())
    fixed_start = await cards.frame(end_rolls.model_dump())

    assert moving is not None
    assert fixed_start is not None
    assert frame_periods(moving.recipe) == {"2019", "2022"}
    assert frame_periods(fixed_start.recipe) == {"2022"}
    # "Since 2019" names the fixed start of one frame and a moving bound of the other.
    since = _card(end_rolls.model_dump(), title="Growth since 2019")
    assert await _admit(cards, since) == since
    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, _card(both_roll.model_dump(), title="Growth since 2019"))
    assert withheld.value.refusal["fix"] == {"period": "2019"}


async def test_a_title_on_a_fixed_or_dataset_frame_may_name_any_year(scene: Scene) -> None:
    fixed, recipe = await scene.fixed()
    cards = RollingCards(replay=None)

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
    cards = RollingCards(replay=None)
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
    cards = RollingCards(replay=None)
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


async def _withheld_by_a_queued_mint(scene: Scene) -> Replays | None:
    scene.dataset.answers = [
        VersionPending(job_id="job_" + "0" * 26, status="queued", retry_after_s=1.5)
    ]
    return Replays(scene)


async def _withheld_by_an_unresolved_anchor(scene: Scene) -> Replays | None:
    scene.tools.answers["resolve_anchor"] = SimpleNamespace(
        is_error=True,
        structured_content={
            "code": "rolling_anchor_unresolved",
            "retry_mode": "correct_and_retry",
            "message": "no period is held by half of the series",
        },
    )
    return Replays(scene)


async def _withheld_with_no_replayer(scene: Scene) -> Replays | None:
    del scene
    return None


@pytest.mark.parametrize(
    ("arrange", "code"),
    [
        pytest.param(_withheld_by_a_queued_mint, HarnessCode.ROLLING_REPLAY_PENDING, id="pending"),
        pytest.param(
            _withheld_by_an_unresolved_anchor, HarnessCode.ROLLING_REPLAY_REFUSED, id="refused"
        ),
        pytest.param(
            _withheld_with_no_replayer, HarnessCode.ROLLING_REPLAY_NOT_CONFIGURED, id="no-replayer"
        ),
    ],
)
async def test_a_replay_that_gives_no_frame_withholds_every_card_of_its_series(
    scene: Scene, arrange: Any, code: str
) -> None:
    """The card is sent on no frame: the run's frame took its latest year over
    other series. A second card of the same series does not replay again until
    the wait has passed: the 1.5 s the queued mint named for a replay that ended
    `Pending`, and `WITHHELD_FOR_S` for one that was refused."""
    ref, _ = await scene.rolling()
    replays = await arrange(scene)
    clock = FakeClock()
    cards = RollingCards(replay=replays, clock=clock)
    card = _card(ref.model_dump(), select={"reporter": FRANCE})

    codes = []
    for _ in range(2):
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, card)
        codes.append(withheld.value.refusal["code"])

    assert codes == [code, code]
    assert replays is None or len(replays.populations) == 1
    if replays is None:
        return
    # The dataset answers and the tool works again; the wait has to pass first.
    scene.tools.answers.clear()
    wait = 1.5 if code == HarnessCode.ROLLING_REPLAY_PENDING else WITHHELD_FOR_S
    clock.now = wait - 0.1
    with pytest.raises(CardWithheld):
        await _admit(cards, card)
    assert len(replays.populations) == 1
    clock.now = wait
    assert (await _admit(cards, card))["frame_ref"] != ref.model_dump()
    assert len(replays.populations) == 2


async def test_a_card_whose_recipe_awaits_the_migration_is_held_as_a_wait(
    scene: Scene,
) -> None:
    """A recipe dfo-apis' recipe migration has not made canonical refuses
    `recipe_not_migrated` (`recipe_replay`), which the migration clears, so its cards
    are withheld as pending and draw once the wait has passed on a migrated recipe."""
    ref, _ = await scene.rolling()

    class BeforeTheMigration(Replays):
        migrated = False

        async def __call__(
            self, recipe: Mapping[str, Any], **kwargs: Any
        ) -> Replayed | Pending | Refused:
            version = {} if self.migrated else {"schema_version": 1}
            return await super().__call__(dict(recipe) | version, **kwargs)

    replays = BeforeTheMigration(scene)
    clock = FakeClock()
    cards = RollingCards(replay=replays, clock=clock)
    card = _card(ref.model_dump(), select={"reporter": FRANCE})

    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, card)

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    replays.migrated = True
    clock.now = WITHHELD_FOR_S
    assert (await _admit(cards, card))["frame_ref"] != ref.model_dump()


async def test_a_card_reads_the_recipe_the_migration_wrote_behind_the_same_frame(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """dfo-apis' recipe migration rewrites a frame's stored recipe from version 1
    to 2 under the same pair. A card withheld on the version-1 recipe reads the
    manifest again once the wait has passed, and replays the version-2 recipe."""
    ref, _ = await scene.rolling()
    read_manifest = derived_frames.read_derived_manifest
    migrated = False
    replayed_versions: list[object] = []

    async def migrating_manifest(frame: FrameRef) -> Mapping[str, Any]:
        manifest = await read_manifest(frame)
        if migrated:
            return manifest
        return {**manifest, "recipe": {**manifest["recipe"], "schema_version": 1}}

    class Seen(Replays):
        async def __call__(
            self, recipe: Mapping[str, Any], **kwargs: Any
        ) -> Replayed | Pending | Refused:
            replayed_versions.append(recipe.get("schema_version"))
            return await super().__call__(recipe, **kwargs)

    monkeypatch.setattr(derived_frames, "read_derived_manifest", migrating_manifest)
    replays = Seen(scene)
    clock = FakeClock()
    cards = RollingCards(replay=replays, clock=clock)
    card = _card(ref.model_dump(), select={"reporter": FRANCE})

    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, card)
    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING

    migrated = True
    clock.now = WITHHELD_FOR_S
    assert (await _admit(cards, card))["frame_ref"] != ref.model_dump()
    assert replayed_versions == [1, 2]


async def test_a_card_whose_manifest_recipe_is_marked_frozen_is_withheld_for_good(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A version-1 recipe the manifest marks `frozen` is a row the migration cannot
    settle, so its card is refused (`recipe_frozen`) rather than held as a wait, and
    stays refused after the wait has passed. The mark travels from the manifest's
    `recipe` through `derived_recipe` to the replay."""
    ref, _ = await scene.rolling()
    read_manifest = derived_frames.read_derived_manifest

    async def frozen_manifest(frame: FrameRef) -> Mapping[str, Any]:
        manifest = await read_manifest(frame)
        return {
            **manifest,
            "recipe": {**manifest["recipe"], "schema_version": 1, "frozen": "root_not_read"},
        }

    monkeypatch.setattr(derived_frames, "read_derived_manifest", frozen_manifest)
    replays = Replays(scene)
    clock = FakeClock()
    cards = RollingCards(replay=replays, clock=clock)
    card = _card(ref.model_dump(), select={"reporter": FRANCE})

    for now in (0.0, WITHHELD_FOR_S):
        clock.now = now
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, card)
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED


async def test_a_replay_cut_at_its_deadline_is_tried_again_after_the_wait_it_named(
    scene: Scene,
) -> None:
    """A replay that ended `Pending` withholds its cards for the wait it named,
    not `WITHHELD_FOR_S`."""
    ref, _ = await scene.rolling()
    ran_out = FakeClock()

    class CutAfterTheVerb(Replays):
        async def __call__(
            self, recipe: Any, *, deadline: Any, surface: str, populations: Any, minted: Any
        ) -> Any:
            del deadline
            return await super().__call__(
                recipe,
                deadline=CallDeadline(expires_at=50.0, clock=ran_out),
                surface=surface,
                populations=populations,
                minted=minted,
            )

    def run_out(name: str) -> None:
        ran_out.now = 100.0 if name == "resolve_anchor" else ran_out.now

    scene.tools.after = run_out
    replays = CutAfterTheVerb(scene)
    clock = FakeClock()
    cards = RollingCards(replay=replays, clock=clock)
    card = _card(ref.model_dump(), select={"reporter": FRANCE})

    for _ in range(2):
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, card)
        assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert len(replays.populations) == 1

    ran_out.now = 0.0
    scene.tools.after = None
    clock.now = RESUME_RETRY_AFTER_S
    assert (await _admit(cards, card))["frame_ref"] != ref.model_dump()
    assert len(replays.populations) == 2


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
    replays = Replays(scene)
    cards = RollingCards(replay=replays)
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
    assert replays.populations == []
    # Other series need another frame, which a revise cannot name.
    assert (
        await revise({"select": {"reporter": [FRANCE]}})
        == HarnessCode.ROLLING_SELECT_NEEDS_NEW_FRAME
    )
    # The same card written as a create is moved to that frame, with no second replay.
    created = await _admit(cards, {**stored, "select": {"reporter": [FRANCE]}})
    assert created["frame_ref"] != ref.model_dump()
    assert len(replays.populations) == 1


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


async def test_a_card_on_a_frame_whose_anchor_reaches_past_its_tree_reads_only_the_roots_it_reads(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S1 on A, S2 on B and S3 on C are filters on one latest year over all three,
    because T3 joins S2 with S3 as T2 joins S1 with S2. The runner stores T2's
    anchor as resolved over A, B and C, though T2 reads A and B alone, so T2's
    recipe names C among its roots. C's frame has expired from the store. A card
    drawing every series on T2 is written on it as asked, the frame its recipe
    describes, and a card selecting one reporter is replayed over T2's own pairing
    without opening C."""
    gni, debt = "spec_" + "b" * 32, "spec_" + "c" * 32
    await _other_datasets(scene, gni, debt)
    every = [SPEC, gni, debt]
    s1, s2, s3 = [
        await scene.since(await scene.root(spec_id=spec_id), spec_ids=every) for spec_id in every
    ]
    t2, t3 = [
        await scene.joined(left, right, join_keys=("reporter",))
        for left, right in ((s1, s2), (s2, s3))
    ]
    del t3  # it puts C in the population, and is not drawn
    replays = Replays(scene)
    cards = RollingCards(replay=replays)
    held = await cards.frame(t2.model_dump())
    assert held is not None
    (unread,) = [
        FrameRef.model_validate(root["frame"])
        for root in held.recipe["roots"]
        if root["dataset"]["spec_id"] == debt
    ]
    store = rolling_cards.get_store()
    opened: list[FrameRef] = []

    class Expired:
        """The store as the card rules read root columns from it, C's frame expired.
        The replay reads the store itself, which mints C again."""

        async def open(self, ref: FrameRef) -> Any:
            opened.append(ref)
            if ref == unread:
                raise FrameExpired(ref)
            return await store.open(ref)

    monkeypatch.setattr(rolling_cards, "get_store", Expired)

    drawn = await _admit(cards, _card(t2.model_dump()))

    assert drawn["frame_ref"] == t2.model_dump()
    assert replays.populations == []

    await _admit(cards, _card(t2.model_dump(), select={"reporter": "dcid:FRA"}))

    fra = {"spec_id": SPEC, "bindings": {"reporter": ["dcid:FRA"]}}
    assert [list(call) for call in replays.populations] == [
        [{"pair": [[fra], [{**fra, "spec_id": gni}]], "keys": {"reporter": "reporter"}}]
    ]
    assert unread not in opened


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
    replays = Replays(scene)
    cards = RollingCards(replay=replays)
    assert (await _admit(cards, _card(ref.model_dump())))["frame_ref"] == ref.model_dump()
    assert replays.populations == []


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
    cards = RollingCards(replay=Replays(scene))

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


@pytest.mark.parametrize("join_keys", [("reporter",), ()], ids=["keyed", "auto-detected"])
async def test_a_card_that_narrows_nothing_is_written_on_a_frame_with_its_own_anchor(
    scene: Scene, join_keys: tuple[str, ...]
) -> None:
    """T joins S1 on A with S2 on B, both filters on one latest year over A and
    B, recorded as two flat populations: a direct caller's join, or one minted
    before a keyed join was counted as a pairing. T's tree now gives a pairing,
    or, when its join leaves the keys to auto-detection, each side's population
    flat. A card that narrows no series is still written on T, which its anchor
    covers. One that narrows them replays over the pairing, or over the two
    flat populations."""
    gni = "spec_" + "b" * 32
    await _other_datasets(scene, gni)
    both = [SPEC, gni]
    s1, s2 = [
        await scene.since(await scene.root(spec_id=spec_id), spec_ids=both) for spec_id in both
    ]
    joined = await scene.joined(s1, s2, join_keys=join_keys)
    _, recipe = await scene.stored(joined)
    assert recipe["anchor"] is not None
    replays = Replays(scene)
    cards = RollingCards(replay=replays)

    drawn = await _admit(cards, _card(joined.model_dump()))

    assert drawn["frame_ref"] == joined.model_dump()
    assert replays.populations == []
    narrowing = _card(joined.model_dump(), select={"reporter": "dcid:FRA"})
    await _admit(cards, narrowing)
    fra = {"spec_id": SPEC, "bindings": {"reporter": ["dcid:FRA"]}}
    populations = (
        [{"pair": [[fra], [{**fra, "spec_id": gni}]], "keys": {"reporter": "reporter"}}]
        if join_keys
        else [fra, {**fra, "spec_id": gni}]
    )
    assert [list(call) for call in replays.populations] == [populations]
    # The replay's anchor is the engine's latest period over the recipe's root frames.
    roots = [FrameRef.model_validate(root["frame"]) for root in recipe["roots"]]
    held = [await scene.store.get(root) for root in roots]
    resolved = latest_period(
        TypeAdapter(Populations).validate_python(populations),
        [
            (root.spec_id, admit(frame, content_version=root.content_version))
            for root, (frame, _) in zip(roots, held, strict=True)
        ],
    )
    key = anchor_key(
        populations=populations, roots=[root.model_dump() for root in roots], rule=resolved.rule
    )
    record = await scene.store.get_anchor_record(key)
    assert record is not None
    assert (record.period, list(record.left_out)) == (resolved.period, list(resolved.left_out))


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


def _root_index_past_roots(tree: dict[str, Any]) -> None:
    node = tree
    while "root" not in node:
        node = next(iter(node["inputs"].values()))
    node["root"] = 99


@pytest.mark.parametrize(
    "break_tree",
    [
        _predicate_no_object,
        _category_match_without_column,
        _entity_binding_no_mapping,
        _on_under_a_verb_without_sides,
        _on_a_string,
        _root_index_past_roots,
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
        return anchor_populations(broken, *args, **kwargs)

    monkeypatch.setattr(rolling_cards, "anchor_populations", unwalkable)
    replays = Replays(scene)
    cards = RollingCards(replay=replays)

    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, _card(ref.model_dump(), select={"reporter": FRANCE}))
    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED
    assert replays.populations == []


@pytest.mark.parametrize(
    ("raised", "level"),
    [
        (AnalysisRefused(EngineRefusal.op_spec_invalid(detail="x")), logging.WARNING),
        (KeyError("column"), logging.ERROR),
    ],
    ids=["refusal", "builtin"],
)
@pytest.mark.parametrize("walked", ["anchor_populations", "canonical_populations"])
async def test_a_builtin_out_of_the_walk_is_logged_as_an_error(
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    raised: Exception,
    level: int,
    walked: str,
) -> None:
    """Both withhold the card, whether the walk building the card's populations or
    the one reading the stored tree's own raises, but a builtin exception is what
    an engine regression raises as well as a malformed stored tree, so it logs at
    error."""
    ref, _ = await scene.rolling()

    def walk(*args: Any, **kwargs: Any) -> Any:
        raise raised

    monkeypatch.setattr(rolling_cards, walked, walk)
    cards = RollingCards(replay=Replays(scene))

    with caplog.at_level(logging.DEBUG), pytest.raises(CardWithheld):
        await _admit(cards, _card(ref.model_dump(), select={"reporter": FRANCE}))
    withheld = [r for r in caplog.records if "withheld" in r.getMessage()]
    assert [r.levelno for r in withheld] == [level]


async def test_a_fault_reading_the_roots_columns_is_not_withheld_as_a_refusal(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the engine's walk is read as a refused replay: a `KeyError` raised by the
    read of the roots' columns reaches the caller."""
    ref, _ = await scene.rolling()

    async def broken(self: RollingCards, frame: Any, **_: Any) -> Any:
        del self, frame
        raise KeyError("column")

    monkeypatch.setattr(RollingCards, "_columns", broken)
    cards = RollingCards(replay=Replays(scene))

    with pytest.raises(KeyError):
        await _admit(cards, _card(ref.model_dump(), select={"reporter": FRANCE}))


async def test_only_the_most_recently_used_replays_are_remembered(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past the bound the oldest replay is forgotten, and its card replays again."""
    monkeypatch.setattr(rolling_cards, "MAX_REPLAYS_KEPT", 1)
    ref, _ = await scene.rolling()
    replays = Replays(scene)
    cards = RollingCards(replay=replays)

    async def card_of(reporter: str) -> dict[str, Any]:
        return await _admit(cards, _card(ref.model_dump(), select={"reporter": reporter}))

    france = await card_of(FRANCE)
    await card_of(FRANCE)
    assert len(replays.populations) == 1
    await card_of(BRITAIN)
    assert len(replays.populations) == 2

    assert await card_of(FRANCE) == france
    assert len(replays.populations) == 3


@pytest.mark.parametrize(
    ("surface", "expected"),
    [(None, "studio"), (MCP_SURFACE, "mcp")],
    ids=["default-is-studios", "mcp"],
)
async def test_the_work_a_card_joins_serves_the_surface_the_cards_are_for(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, surface: str | None, expected: str
) -> None:
    """A root mint and a replay of shared work name the surface of the process's cards on
    the wire, and no caller or turn: `/mcp`'s cards do not count as Studio's."""
    ref, _, _ = await _runner_named(scene, monkeypatch, _SUMMED)
    wires: list[Wire] = []

    async def mint(record: MintRecord, *, deadline: CallDeadline) -> Any:
        wires.append(wire_identity())
        return await scene.dataset(record, deadline=deadline)

    surfaces: list[str] = []

    async def replay(recipe: Mapping[str, Any], *, surface: str, **kwargs: Any) -> Any:
        del recipe, kwargs
        surfaces.append(surface)
        wires.append(wire_identity())
        return Replayed(frame=_REPLAYED, recipe={})

    cards = RollingCards(
        replay=replay, mint_root=mint, **({} if surface is None else {"surface": surface})
    )

    await _admit(cards, _card(ref.model_dump(), select={"reporter": [FRANCE]}))

    assert surfaces == [expected]
    assert len(wires) == 2
    assert set(wires) == {shared_wire(expected)}


async def test_replays_past_the_bound_are_withheld_as_pending_and_hold_nothing(
    scene: Scene,
) -> None:
    """With `max_replays` replays running, a card of other series is told to wait
    `REPLAYS_BUSY_RETRY_S` and starts none, and cards of series already replaying join
    that replay."""
    ref, _ = await scene.rolling()
    release = asyncio.Event()
    started = asyncio.Event()
    replays = Replays(scene)

    async def gated(recipe: Mapping[str, Any], **kwargs: Any) -> Any:
        started.set()
        await release.wait()
        return await replays(recipe, **kwargs)

    cards = RollingCards(replay=gated, max_replays=1)
    first = asyncio.create_task(
        _admit(cards, _card(ref.model_dump(), select={"reporter": [FRANCE]}))
    )
    await started.wait()

    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, _card(ref.model_dump(), select={"reporter": [BRITAIN]}))

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert withheld.value.held_for_s == rolling_cards.REPLAYS_BUSY_RETRY_S
    joined = asyncio.create_task(
        _admit(cards, _card(ref.model_dump(), type="table", select={"reporter": [FRANCE]}))
    )
    release.set()
    moved, together = await asyncio.gather(first, joined)
    assert moved["frame_ref"] == together["frame_ref"] != ref.model_dump()
    assert len(replays.populations) == 1


async def test_a_card_whose_work_the_shutdown_ends_is_pending(scene: Scene) -> None:
    """The process lifecycle's close ends a replay a card waits on before it returns.
    That card, and a card written after it, are told to wait as a card that stopped
    waiting is, with nothing held against the series and no replay started; a window
    read after it reads nothing."""
    ref, _ = await scene.rolling()
    started = asyncio.Event()
    ended: list[str] = []

    async def hung(recipe: Mapping[str, Any], **kwargs: Any) -> Any:
        del recipe, kwargs
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            ended.append("replay")

    cards = RollingCards(replay=hung)
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})
    waiting = asyncio.create_task(_admit(cards, card))
    await started.wait()

    await LIFECYCLE.close()

    assert ended == ["replay"]
    with pytest.raises(CardWithheld) as during:
        await waiting
    with pytest.raises(CardWithheld) as after:
        await _admit(cards, card)
    for withheld in (during.value, after.value):
        assert withheld.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
        assert withheld.held_for_s == rolling_cards.CALLER_WAIT_RETRY_S
    assert ended == ["replay"]
    assert not cards._withheld

    async def read() -> Any:
        raise AssertionError("the window read started")

    with pytest.raises(WindowUnread) as unread:
        await cards.kept_window({"spec_id": "spec_a", "content_version": "ocv_a"}, read)
    assert unread.value.code == "service_unavailable"


async def test_a_busy_card_of_a_frame_with_no_replay_running_reads_no_columns(
    scene: Scene,
) -> None:
    """With `max_replays` replays running, none of them of this card's frame, the card is
    told to wait before its column read starts."""
    ref, _ = await scene.rolling()
    read: list[object] = []

    async def column_read(frame: Any, **kwargs: Any) -> Any:
        read.append(frame)
        raise AssertionError("the column read started")

    cards = RollingCards(replay=Replays(scene), max_replays=1)
    cards._read_columns = column_read  # type: ignore[method-assign]
    cards._running.start(("spec_other", "ocv_other", b""), asyncio.Event().wait)
    try:
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, _card(ref.model_dump(), select={"reporter": [FRANCE]}))
    finally:
        cards._running.cancel_all()

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert withheld.value.held_for_s == rolling_cards.REPLAYS_BUSY_RETRY_S
    assert read == []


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
        await RollingCards(replay=None).written(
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

    cards = RollingCards(replay=None)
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
            await _admit(RollingCards(replay=None), card)
        missed = list(asked)
        set_definition_store(WindowDefinitions({"kind": "range", "start_year": 2010}))
        admitted = await _admit(RollingCards(replay=None), card)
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
        await _admit(RollingCards(replay=None), _card(_DERIVED, window=_WINDOW))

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
            assert await _admit(RollingCards(replay=None), card) == card
        else:
            with pytest.raises(CardWithheld) as withheld:
                await _admit(RollingCards(replay=None), card)
            assert withheld.value.refusal["code"] == code
    finally:
        set_definition_store(None)

    assert reads == []


_DATASET_FRAME = FrameRef(spec_id="spec_" + "5" * 32, content_version="cv_" + "b" * 32)


def _failing_apis(fault: str) -> LiveApisClient:
    """A dfo-apis client whose version manifest read fails as `fault` names."""

    def answer(request: httpx2.Request) -> httpx2.Response:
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
            await _admit(
                RollingCards(replay=None), _card(_DATASET_FRAME.model_dump(), window=_WINDOW)
            )
    finally:
        set_definition_store(None)
        await reset_record_lookup()

    expected = HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW if scoped else unread
    assert withheld.value.refusal["code"] == expected
    retry = withheld.value.refusal["retry_mode"]
    assert (retry == RetryMode.RETRY_AFTER_DELAY) is (
        not scoped and unread == "service_unavailable"
    )


async def test_a_busy_card_whose_kept_column_names_have_lapsed_reads_no_columns(
    scene: Scene,
) -> None:
    """Kept names serve cards only while they last (`KEPT_FOR_S`); once they lapse the
    card's read is new work, which `max_replays` replays already running refuse."""
    ref, _ = await scene.rolling()
    clock = FakeClock()
    cards = RollingCards(replay=Replays(scene), max_replays=1, clock=clock)
    read: list[object] = []

    async def column_read(frame: Any, **kwargs: Any) -> Any:
        read.append(frame)
        raise AssertionError("the column read started")

    cards._read_columns = column_read  # type: ignore[method-assign]
    cards._root_columns[(ref.spec_id, ref.content_version)] = (-1.0, [])
    cards._running.start(("spec_other", "ocv_other", b""), asyncio.Event().wait)
    try:
        with pytest.raises(CardWithheld) as withheld:
            await _admit(cards, _card(ref.model_dump(), select={"reporter": [FRANCE]}))
    finally:
        cards._running.cancel_all()

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert read == []


async def test_a_refusal_held_for_a_frames_column_read_answers_before_the_callers_time_is_checked(
    scene: Scene,
) -> None:
    """The hold on a frame whose column read was refused is checked first, so the card hears
    the refusal it is held under, not a pending for the replays running or its own time."""
    ref, _ = await scene.rolling()
    cards = RollingCards(replay=Replays(scene), max_replays=1)
    refusal = harness_refusal(code=HarnessCode.ROLLING_REPLAY_REFUSED, message="held")
    cards._unread[(ref.spec_id, ref.content_version)] = (1e12, refusal)
    cards._running.start(("spec_other", "ocv_other", b""), asyncio.Event().wait)
    try:
        with pytest.raises(CardWithheld) as withheld:
            await cards.admit(
                {"intent": _card(ref.model_dump(), select={"reporter": [FRANCE]})},
                read_view=Platform().view,
                read_stored=Platform().stored,
                deadline=CallDeadline.after(0.0),
            )
    finally:
        cards._running.cancel_all()

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED


async def test_a_hold_on_a_frames_column_read_does_not_bind_a_card_that_finds_the_names_kept(
    scene: Scene,
) -> None:
    """A hold left by an earlier refused read lapses on its own clock, but the names a later
    read kept serve every card that needs no read, as before the hold was checked first: the
    card is written, and only a card that must read the names meets the hold."""
    ref, _ = await scene.rolling()
    cards = RollingCards(replay=Replays(scene))
    card = _card(ref.model_dump(), select={"reporter": [FRANCE]})
    first = await _admit(cards, card)
    pair = (ref.spec_id, ref.content_version)
    assert cards._columns_kept(pair)
    refusal = harness_refusal(code=HarnessCode.ROLLING_REPLAY_REFUSED, message="held")
    cards._unread[pair] = (1e12, refusal)

    again = await _admit(cards, card)

    assert again == first
    del cards._root_columns[pair]
    with pytest.raises(CardWithheld) as withheld:
        await _admit(cards, card)
    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED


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

    cards = RollingCards(replay=None, **({} if surface is None else {"surface": surface}))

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

    cards = RollingCards(replay=None)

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
            return problem_response("not_found")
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
    cards = RollingCards(replay=None)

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
    cards = RollingCards(replay=None)
    LIFECYCLE.shut()

    admitted = await cards.admit(args, read_view=_reads_nothing, read_stored=_reads_nothing)

    assert admitted.args == args


async def test_a_dataset_frame_does_not_roll_once_the_gate_shuts() -> None:
    """`describe_frame`'s rolling check of a dataset frame needs no shared work."""
    LIFECYCLE.shut()

    assert await RollingCards(replay=None).frame(_DATASET_FRAME.model_dump()) is None


async def test_a_rolling_card_whose_gate_shut_while_its_recipe_was_read_reads_no_view(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write admitted before the gate shut, whose frame turns out to roll, is withheld
    pending before it reads the frame's view."""
    ref, _ = await scene.rolling()
    read_recipe = rolling_cards._recipe_of
    views: list[object] = []

    async def recipe_then_shut(frame: Any) -> Any:
        recipe = await read_recipe(frame)
        LIFECYCLE.shut()
        return recipe

    async def view(frame_ref: Mapping[str, Any]) -> Any:
        views.append(frame_ref)
        raise AssertionError("the view was read after the gate shut")

    monkeypatch.setattr(rolling_cards, "_recipe_of", recipe_then_shut)
    cards = RollingCards(replay=Replays(scene))

    with pytest.raises(CardWithheld) as withheld:
        await cards.admit(
            {"intent": _card(ref.model_dump(), select={"reporter": [FRANCE]})},
            read_view=view,
            read_stored=_reads_nothing,
        )

    assert withheld.value.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert views == []
