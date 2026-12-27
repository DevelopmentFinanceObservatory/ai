"""Rollback coverage for charts and their rolling-card rules."""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from types import ModuleType, SimpleNamespace
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_mcp.runner.derived import (
    DerivedUnread,
)
from common.apis.errors import LiveApisError
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records import record_verdict
from common.materialisation.records.mint_record import (
    DEFAULT_MINT_OPTIONS,
    MintRecord,
    read_mint_record,
)
from common.materialisation.records.record_lookup import (
    FrameGone,
    FrameNotNamed,
    FrameRevoked,
    reset_record_lookup,
    set_record_lookup,
)
from common.materialisation.records.record_verdict import lookups_for_call
from common.materialisation.store import FrameIntegrityError
from common.materialisation.stores import holder
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.meta_keys import (
    RESOLVED_PAYLOAD_META_KEY,
)
from common.mcp.refusal import RetryMode
from common.service.caller import MCP_SURFACE
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.identity import IdentityMismatch
from data_mcp.definitions.protocol import DefinitionStoreUnavailable, StoredDefinition
from dfo_analysis_engine.verbs.aggregate import run_aggregate
from dfo_frame_grammar import Frame
from fastmcp.tools.base import ToolResult
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.cuts import NO_RECORD, CardRecord, Cut, CutTitle, Ranking
from harness.cards.charts.facts import (
    ChartIntent,
    ChartRequest,
    Reads,
    latest_window,
)
from harness.cards.charts.rows import VERSION_TYPES_TOOL
from harness.cards.frames.ranking import PlanRanking
from harness.cards.rolling import cards as rolling_cards
from harness.cards.rolling.cards import RollingCards, WindowUnread
from harness.pipeline.contracts import HarnessCode
from harness.public_mcp.catalogue import (
    STORED,
)
from harness.public_mcp.ops.executor import OpResult
from harness.public_mcp.tools.chart import readers
from harness.public_mcp.tools.chart import revise as revise_
from harness.public_mcp.tools.chart import run as chart
from harness.public_mcp.tools.chart.run import (
    run_chart,
)
from harness.settings import Settings
from harness.studio.clients.executor import McpExecutor
from harness.studio.edit import decide
from mcp.types import TextContent
from testkit.harness.chart_limits import LIMITS, admit

from ...support.cards.rolling_cards import (
    REPORTERS,
    STAT_VAR,
    Scene,
    WindowDefinitions,
    apis_definitions,
    one_reporter_ahead,
)
from ...support.runner_frames import hold_root
from .test_chart import (
    _DERIVED_KIND_FRAME,
    _KIND,
    _KINDS_SERVED,
    _MEMBERS,
    _PARTY_KINDS,
    _WROTE,
    CAPS,
    DEU,
    FRANCE,
    LATEST,
    ODA,
    _Answers,
    _KindsAnswers,
    _KindsServed,
    _NoCalls,
    _Rolling,
    _studio_decides,
    _twelve,
    _twelve_providers_held,
    _view,
    _write_of,
    _written,
)
from .test_chart import (
    held as held,  # noqa: PLC0414 -- register the shared pytest fixture
)


def _legacy_named_record() -> ModuleType:
    from common.materialisation.records.legacy import named_record  # noqa: PLC0415

    return named_record


def _legacy_rolling() -> ModuleType:
    from harness.cards.rolling.legacy import cards  # noqa: PLC0415

    return cards


def _serve_derived(
    monkeypatch: pytest.MonkeyPatch,
    dimension: str,
    members: list[str],
    stat_var: str,
    *,
    kinds: bool = False,
) -> None:
    """Serve every derived frame's file as dfo-apis' analysis runner would, holding
    each of `members` of `dimension` from 2015 to 2022, its value its place in
    `members`, so the chart's rows are counted. With `kinds` each row holds its member's
    kind."""
    from harness.cards.frames.legacy.derived import DerivedFile  # noqa: PLC0415

    rows = [
        {
            "stat_var": stat_var,
            dimension: member,
            **({f"{dimension}_party_kind": "party"} if kinds else {}),
            "time_period": str(year),
            "value": float(number + 1),
            "unit": "USDollar",
        }
        for number, member in enumerate(members)
        for year in range(2015, 2023)
    ]
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    served = DerivedFile(data=buffer.getvalue(), num_rows=len(rows), rank_positions=False)

    async def derived(_: FrameRef) -> DerivedFile:
        return served

    monkeypatch.setattr(frame_rows, "derived_file", derived)


@pytest.mark.parametrize("count", [30, 5], ids=["over-the-cap", "under-the-cap"])
@pytest.mark.parametrize("ranking", ["ascending", "descending", None])
async def test_a_ranked_bar_and_studios_edits_of_it_follow_the_plans_ranking(
    monkeypatch: pytest.MonkeyPatch, ranking: Any, count: int
) -> None:
    """A ranked bar names no order, so it keeps and orders the donors its frame's plan
    ranks, lowest first for one that ranks the lowest first, and draws the largest first
    with no ranking. Studio's change of its type keeps those donors in that order,
    whichever order DFO stored on the card. An order the user picks wins, a later change
    of type keeps it, and a card naming no donors is cut to the ones it puts first, which
    its title then states. A user who removes the order gets none, kept by a later change
    of type. A chart whose ranking cannot be read for now is refused, to be drawn again,
    and one whose frame's definition is gone is drawn largest first."""
    ref = {"spec_id": "ops_" + "e" * 32, "content_version": "ocv_" + "e" * 32}
    members = _MEMBERS[:count]
    _serve_derived(monkeypatch, "financingProvider", members, ODA, kinds=True)

    async def held(_: FrameRef) -> PlanRanking | None:
        return ranking and PlanRanking(
            column="provider", direction=ranking, ranked_column="provider"
        )

    monkeypatch.setattr(frame_rows, "plan_ranking", held)
    raw = json.loads(_view(members, coverage=["2015", "2022"]).content[0].text)
    kind = {"name": "financingProvider_party_kind", "values": ["party"], "total_count": 1}
    raw["dimensions"].append(kind)
    view = ToolResult(content=[TextContent(type="text", text=json.dumps(raw))])
    view.structured_content = raw
    executor = _Answers(describe_frame=[view], write_component=[_WROTE])

    result = await run_chart({"frame_ref": ref, "recipe": "ranked_bar"}, executor)

    assert result.ok, result.text
    drawn = _write_of(executor)["intent"]
    lowest_first = ranking == "ascending"
    cap = CAPS["ranked_bar"]
    kept = members[:cap] if lowest_first else members[-cap:]
    first = ranking or "descending"
    assert sorted(drawn["select"]["financingProvider"]) == kept
    assert drawn["order"]["direction"] == first
    if count > cap:
        assert f"the {cap} {'smallest' if lowest_first else 'largest'} of the 30" in result.text

    async def edited(
        stored: dict[str, Any], change: dict[str, Any], record: CardRecord
    ) -> tuple[dict[str, Any], CardRecord]:
        retyped = "type" in change
        draft = {**stored, **change} if retyped else change
        studio = await decide.decided_edit(
            _NoCalls(),  # ty: ignore[invalid-argument-type] -- an edit that makes no call
            component_id="cmp_1",
            stored=stored,
            edit=decide.drafted_edit(
                stored,
                patch=None if retyped else draft,
                recreate=draft if retyped else None,
                record=record,
            ),
            drafted=draft,
            recreate=retyped,
            viewed={"outcome": "ok", "view": raw},
            write_deadline_s=60.0,
            record=record,
        )
        assert isinstance(studio, decide.EditDecided), studio
        return studio.written, studio.record

    for stored_direction in ("ascending", "descending") if ranking else ("descending",):
        stored = {**drawn, "order": {"by": "value", "direction": stored_direction}}
        table, record = await edited(stored, {"type": "table"}, NO_RECORD)
        assert sorted(table["select"]["financingProvider"]) == kept
        assert (table["order"]["direction"], record) == (first, NO_RECORD)

    other = "descending" if lowest_first else "ascending"
    pick = {"order": {"by": "value", "direction": other}}
    picked, record = await edited(drawn, pick, NO_RECORD)
    assert (picked["order"]["direction"], record.chosen_order) == (other, other)
    named = {key: value for key, value in drawn["select"].items() if key != "financingProvider"}
    recut, _ = await edited(drawn, {"type": "table", "select": named, **pick}, NO_RECORD)
    ends = members[-cap:] if lowest_first else members[:cap]
    if count > cap:
        assert sorted(recut["select"]["financingProvider"]) == ends
    assert recut["order"]["direction"] == other
    for change in ({"type": "table"}, {"window": {"start": "2018", "end": "2020"}}):
        later, record = await edited(picked, change, record)
        assert sorted(later["select"]["financingProvider"]) == kept
        assert (later["order"]["direction"], record.chosen_order) == (other, other)

    if count > cap:
        was, now = ("smallest", "largest") if lowest_first else ("largest", "smallest")
        user = "Aid by donor (24 largest of 53 in 2024)"
        title = CutTitle(
            subject=user, cut=Cut(drawn=cap, ranking=Ranking(was), holding=30, period="2022")
        )
        kept_title = CardRecord.from_json(CardRecord(title=title).as_json())
        titled = {**drawn, "title": title.text}
        recuts = {"type": "bar_chart", "select": named, **pick}
        fewer = {"select": {**drawn["select"], "financingProvider": members[:2]}}
        now_cut = f"({cap} {now} of 30 in 2022)"
        retitled, record = await edited(titled, recuts, kept_title)
        assert retitled["title"] == f"{user} {now_cut}"
        assert record.title is not None and record.title.text == retitled["title"]
        tabled, record = await edited(
            titled, {**recuts, "type": "table", "window": None}, kept_title
        )
        assert tabled["title"] == f"{user}, 2015 to 2022 {now_cut}"
        # The bar it is changed back to leaves out the years the table states.
        named_again = {**recuts, "order": drawn["order"]}
        barred, _ = await edited(tabled, named_again, record)
        assert barred["title"] == f"{user} ({cap} {was} of 30 in 2022)"
        uncut, record = await edited(titled, fewer, kept_title)
        assert (uncut["title"], record.title) == (user, None)

        # A card with no record states the cut its own members and period make, or its
        # title is its user's, which gains the new cut.
        old = {**drawn, "title": f"Aid by donor ({cap} largest of 30 in 2022)"}
        retitled, record = await edited(old, recuts, NO_RECORD)
        assert retitled["title"] == f"Aid by donor {now_cut}"
        assert record.title is not None and record.title.subject == "Aid by donor"
        for change, stated in ((recuts, f"{user} {now_cut}"), (fewer, user)):
            unstated, record = await edited({**drawn, "title": user}, change, NO_RECORD)
            assert unstated["title"] == stated
            assert (record.title is not None) == (change is recuts)

    plain, record = await edited(drawn, {"order": None}, NO_RECORD)
    assert CardRecord.from_json(record.as_json()).chosen_order == "unordered"
    if ranking or count <= cap:
        assert "order" not in plain
    later, record = await edited(plain, {"type": "table"}, record)
    assert ("order" in later, record.chosen_order) == ("order" in plain, "unordered")

    async def gone(_: FrameRef) -> Any:
        raise LiveApisError(status=410, code="dataset_gone", detail="gone", retryable=False)

    monkeypatch.setattr(frame_rows, "plan_ranking", gone)
    unranked = _Answers(describe_frame=[view], write_component=[_WROTE])
    result = await run_chart({"frame_ref": ref, "recipe": "ranked_bar"}, unranked)
    assert result.ok, result.text
    assert _write_of(unranked)["intent"]["order"]["direction"] == "descending"

    async def unheld(_: FrameRef) -> Any:
        raise LiveApisError(status=503, code="upstream_error", detail="busy", retryable=True)

    monkeypatch.setattr(frame_rows, "plan_ranking", unheld)
    unread = await run_chart(
        {"frame_ref": ref, "recipe": "ranked_bar"}, _Answers(describe_frame=[view])
    )
    assert (unread.refusal or {})["code"] == "service_unavailable"


@pytest.fixture
async def rolling_scene(runner: Any) -> AsyncIterator[Scene]:
    async with one_reporter_ahead(runner) as made:
        yield made


_FRANCE_ONLY = {"frame_ref": None, "recipe": "trend", "compare": "reporter", "show": [FRANCE]}


_EVERY_REPORTER = {**_FRANCE_ONLY, "show": list(REPORTERS)}


async def test_a_chart_of_a_frame_with_no_latest_period_yet_answers_rolling_replay_pending(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recipe read that tells whether a frame rolls failed in a way a retry may mend,
    so no card is written and the caller is told to repeat the call."""
    ref, _ = await rolling_scene.rolling()

    async def unread(frame: FrameRef) -> None:
        raise DerivedUnread(code="upstream_error", retryable=True, detail=frame.spec_id)

    monkeypatch.setattr(_legacy_rolling(), "derived_recipe", unread)
    executor = _Rolling()

    result = await run_chart(
        {**_FRANCE_ONLY, "frame_ref": ref.model_dump()},
        executor,
        rolling=RollingCards(),
    )

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert result.refusal["retry_mode"] == RetryMode.RETRY_AFTER_DELAY
    assert result.refusal["retry_after_s"] == rolling_cards.CALLER_WAIT_RETRY_S
    assert executor.sent("write_component") == []
    assert result.expansion == ()


async def test_a_lost_rolling_frame_is_rebuilt_once_and_charted_and_a_second_loss_refuses(
    rolling_scene: Scene,
) -> None:
    """The public profile rebuilds a frame as `describe_frame` reads it. The chart's read
    and the card rules' read of the frame are one call, so it is rebuilt once. A frame
    the rebuild loses again refuses `frame_unavailable` and writes nothing."""
    ref, _ = await rolling_scene.rolling()
    arguments = {**_EVERY_REPORTER, "frame_ref": ref.model_dump()}
    cards = RollingCards(surface=MCP_SURFACE)

    rebuilt = _Rolling(lost=True)
    charted = await run_chart(arguments, rebuilt, rolling=cards)

    assert charted.ok, charted.text
    assert rebuilt.rebuilds == 1
    assert len(rebuilt.sent("write_component")) == 1

    lost_again = _Rolling(lost=True, holds=False)
    refused = await run_chart(arguments, lost_again, rolling=cards)

    assert refused.refusal is not None
    assert refused.refusal["code"] == "frame_unavailable"
    assert lost_again.rebuilds == 1
    assert lost_again.sent("write_component") == []


async def test_a_chart_of_one_series_of_a_rolling_version_1_frame_is_told_to_compute_it_again(
    rolling_scene: Scene,
) -> None:
    """The frame's latest year was counted over three reporters and nothing computes the
    frame again, so a chart of one is refused before any write, with what to call."""
    ref, _ = await rolling_scene.rolling()
    executor = _Rolling()

    result = await run_chart(
        {**_FRANCE_ONLY, "frame_ref": ref.model_dump()},
        executor,
        rolling=RollingCards(surface=MCP_SURFACE),
    )

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.ROLLING_REPLAY_REFUSED
    assert result.refusal["retry_mode"] == RetryMode.CORRECT_AND_RETRY
    assert "get_data" in result.refusal["message"]
    assert executor.sent("write_component") == []


_CLOSED = {"kind": "range", "start_year": 2010, "end_year": 2020}


_OPEN = {"kind": "range", "start_year": 2010}


_DATASET = "spec_" + "d" * 32


def _record(scope: dict[str, Any]) -> MintRecord:
    """A mint record of `DEU` naming the dataset definition `_DATASET`, with `scope`."""
    return MintRecord(
        frame=FrameRef(**DEU),
        dataset=FrameRef(spec_id=_DATASET, content_version="cv_" + "d" * 32),
        options=dict(DEFAULT_MINT_OPTIONS),
        scope=scope,
    )


_UNREADABLE = object()


class _Definitions:
    """A definition store holding one identity, or failing as an unreachable backend does."""

    def __init__(self, identity: Any) -> None:
        self.identity = identity

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        if self.identity is _UNREADABLE:
            raise DefinitionStoreUnavailable("backend down")
        if self.identity is None:
            return None
        return StoredDefinition(
            spec_id=spec_id,
            schema_version=schema_version,
            canonical_bytes=json.dumps(self.identity).encode(),
        )


@pytest.mark.parametrize(
    ("scope", "identity", "outcome"),
    [
        pytest.param(_CLOSED, None, "closed", id="definition-not-held-scope-window-ends"),
        pytest.param(_OPEN, None, "drawn", id="definition-not-held-scope-window-open"),
        pytest.param(_OPEN, {"requested_window": _CLOSED}, "closed", id="definition-wins"),
        pytest.param(
            {}, {"requested_window": _CLOSED}, "closed", id="definition-ends-no-scope-window"
        ),
        pytest.param({}, {"requested_window": _OPEN}, "drawn", id="definition-has-no-end"),
        pytest.param({}, {}, "drawn", id="definition-states-no-window"),
        pytest.param({}, _UNREADABLE, "unavailable", id="definition-store-unreachable"),
        pytest.param({}, None, "unknown", id="neither-states-it"),
    ],
)
async def test_a_relative_period_on_a_frame_fetched_to_a_stated_year_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    scope: dict[str, Any],
    identity: Any,
    outcome: str,
) -> None:
    """The window a dataset frame was fetched with is the `requested_window` of the
    definition its mint record names when that is held, else the record's `scope.window`,
    read as Studio reads it (`RollingCards.window`). A definition that states none draws; an unreachable store refuses
    `service_unavailable` to repeat; a record that states nothing and a definition not
    held leave the window unknown, `frame_unavailable`."""
    asked: list[tuple[str, str]] = []

    async def mint_record(spec_id: str, content_version: str, *, logger: Any) -> Any:
        del logger
        asked.append((spec_id, content_version))
        return _record({"window": scope} if scope else {})

    _patch_mint(monkeypatch, mint_record)
    set_definition_store(_Definitions(identity))
    executor = _Rolling()

    try:
        with caplog.at_level(logging.WARNING, logger=rolling_cards.logger.name), lookups_for_call():
            result = await run_chart(
                {
                    "frame_ref": DEU,
                    "recipe": "trend",
                    "compare": "reporter",
                    "show": [FRANCE],
                    "window": {"start": {"anchor": "latest", "offset": -3}, "end": LATEST},
                },
                executor,
                rolling=RollingCards(),
            )
    finally:
        set_definition_store(None)

    # The call's verdict read (`_frame_refused`), and the window read, which runs as work
    # several calls may join and so reads the record itself.
    assert asked == [(DEU["spec_id"], DEU["content_version"])] * 2
    if outcome == "unavailable":
        assert result.refusal is not None
        assert result.refusal["code"] == "service_unavailable"
        assert result.refusal["retry_mode"] == RetryMode.RETRY_AFTER_DELAY
        assert result.refusal["retry_after_s"] == rolling_cards.WINDOW_RETRY_S
        assert executor.sent("write_component") == []
    elif outcome == "closed":
        assert result.refusal is not None
        assert result.refusal["code"] == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW
        assert result.refusal["fix"]["end_year"] == _CLOSED["end_year"]
        assert result.refusal["fix"]["argument"] == "frame_ref"
        assert executor.sent("write_component") == []
    elif outcome == "unknown":
        assert result.refusal is not None
        assert result.refusal["code"] == "frame_unavailable"
        assert result.refusal["retry_mode"] == RetryMode.CORRECT_AND_RETRY
        assert result.refusal["fix"]["argument"] == "window"
        assert executor.sent("write_component") == []
    else:
        assert result.ok, result.text
        assert len(executor.sent("write_component")) == 1
    assert any(
        r.levelno == logging.WARNING and _DATASET in r.getMessage() for r in caplog.records
    ) is (identity is _UNREADABLE or identity is None)


def _stored_write(title: str, *, basis: list[str]) -> ToolResult:
    """A create's reply as presentation-mcp sends it for a headline card: the payload
    with its fact summary, the token, and the resolved revision under `_meta`, which
    holds the title drawn and the labels of the periods `change.basis` resolved to."""
    reply = _written("cmp_01M8EA9K7RHSEMB9KP4AMG1RE1", "cmw_Su0XPAJuAnbLHSi2OA4haA")
    resolved = {"component": {"title": {"text": title}, "change": {"basis": basis}}}
    return ToolResult(
        content=reply.content, meta={**(reply.meta or {}), RESOLVED_PAYLOAD_META_KEY: resolved}
    )


def _patch_mint(monkeypatch: pytest.MonkeyPatch, read: Callable[..., Awaitable[Any]]) -> None:
    """Serve the mint record of `DEU` from `read(spec_id, content_version, logger=None)` as
    the process's materialisation store: it answers `None` for a record not held, which
    dfo-apis does not name either, and raises when the store is down. Any other frame, a
    root a card is replayed from, is read from the store the test already set."""
    elsewhere = holder.get_store

    async def get_mint_record(ref: Any) -> Any:
        if ref.spec_id == DEU["spec_id"]:
            return await read(ref.spec_id, ref.content_version, logger=None)
        return await elsewhere().get_mint_record(ref)

    async def not_named(ref: Any, *, logger: Any) -> Any:
        del ref, logger
        return FrameNotNamed()

    async def no_trace(ref: Any) -> None:
        # No frame read from a `/v2` version (`holder.stored_version`).
        del ref

    store = SimpleNamespace(get_mint_record=get_mint_record, get_trace=no_trace)
    monkeypatch.setattr(holder, "get_store", lambda: store)
    monkeypatch.setattr(_legacy_named_record(), "named_record", not_named)


async def _no_mint_record(spec_id: str, content_version: str, *, logger: Any) -> None:
    del spec_id, content_version, logger


async def _open_mint_record(spec_id: str, content_version: str, *, logger: Any) -> Any:
    """A mint record whose frame was fetched with a window that has no end."""
    del spec_id, content_version, logger
    return _record({"window": _OPEN})


@pytest.mark.parametrize(
    ("title", "refused"),
    [
        pytest.param("Aid in 2022 vs 2021", True, id="names-both-resolved-periods"),
        pytest.param("Aid against last year", False, id="names-none"),
    ],
)
async def test_a_headline_title_naming_a_period_the_platform_resolved_is_refused_after_the_write(
    monkeypatch: pytest.MonkeyPatch, title: str, refused: bool
) -> None:
    """A window of the latest two periods states the basis `{latest, -1}`, which
    resolves as the card is stored, so its title is judged against the periods the
    platform drew, as Studio's is after the same write."""
    _patch_mint(monkeypatch, _open_mint_record)
    executor = _Rolling(written=_stored_write(title, basis=["2021", "2022"]))

    result = await run_chart(
        {
            "frame_ref": DEU,
            "recipe": "headline",
            "compare": "reporter",
            "show": [FRANCE],
            "title": title,
            "window": {"start": {**LATEST, "offset": -1}, "end": LATEST},
        },
        executor,
        rolling=RollingCards(),
    )

    [write] = executor.sent("write_component")
    assert write["intent"]["change"]["basis"] == [{"anchor": "latest", "offset": -1}, LATEST]
    if refused:
        assert result.refusal is not None
        assert result.refusal["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
        assert result.refusal["fix"]["argument"] == "title"
        # The write came first, so the caller learns that a new title stores a second chart.
        assert result.refusal["message"].endswith(STORED)
    else:
        assert result.ok, result.text


_RELATIVE = {"start": {"anchor": "latest", "offset": -3}, "end": LATEST}


_RELATIVE_TREND = {
    "recipe": "trend",
    "compare": "reporter",
    "show": [FRANCE],
    "window": _RELATIVE,
}


_FIXED_TREND = {**_RELATIVE_TREND, "window": {"start": "2019", "end": "2022"}}


class _SlowDefinitions:
    """A definition store that answers after `delay_s` with an open window, counting reads."""

    def __init__(self, delay_s: float) -> None:
        self.delay_s = delay_s
        self.reads: list[str] = []

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition:
        self.reads.append(spec_id)
        await asyncio.sleep(self.delay_s)
        return StoredDefinition(
            spec_id=spec_id,
            schema_version=schema_version,
            canonical_bytes=json.dumps({"requested_window": _OPEN}).encode(),
        )


async def test_a_window_read_that_runs_long_refuses_to_repeat_and_the_retry_is_answered_from_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A window read past `WINDOW_WAIT_S`, here the definition store's, refuses `service_unavailable` with
    `retry_after_delay` and writes nothing. The read is shielded and its answer kept
    (`RollingCards.kept_window`), so the retry draws the card with no second read."""
    monkeypatch.setattr(rolling_cards, "WINDOW_WAIT_S", 0.02)
    _patch_mint(monkeypatch, _open_mint_record_without_window)
    slow = _SlowDefinitions(0.2)
    reads = slow.reads
    set_definition_store(slow)
    executor = _Rolling()
    arguments = {"frame_ref": DEU, **_RELATIVE_TREND}
    cards = RollingCards()

    try:
        async with asyncio.timeout(5):
            with lookups_for_call():
                first = await run_chart(arguments, executor, rolling=cards)
            await asyncio.sleep(0.4)
            with lookups_for_call():
                retry = await run_chart(arguments, executor, rolling=cards)
    finally:
        set_definition_store(None)

    assert first.refusal is not None
    assert first.refusal["code"] == "service_unavailable"
    assert first.refusal["retry_mode"] == RetryMode.RETRY_AFTER_DELAY
    assert len(executor.sent("write_component")) == 1
    assert retry.ok, retry.text
    assert len(reads) == 1


async def test_a_window_read_outliving_the_call_that_started_it_serves_the_calls_that_joined_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The window read is work several calls join, so it belongs to none of them: when the
    call that started it ends, `lookups_for_call` cancels that call's verdict reads, and the
    read, still running, must not go with them. A slow mint record read past
    `WINDOW_WAIT_S` gives the starting call and a call that joined it a clean
    `service_unavailable`, and a retry once the read has finished is answered from it, the
    record read once."""
    monkeypatch.setattr(rolling_cards, "WINDOW_WAIT_S", 0.1)
    reads: list[str] = []

    async def slow(spec_id: str, content_version: str, *, logger: Any) -> Any:
        del content_version, logger
        reads.append(spec_id)
        await asyncio.sleep(0.3)
        return _record({"window": _OPEN})

    _patch_mint(monkeypatch, slow)
    set_definition_store(_Definitions(None))
    cards = RollingCards()

    async def call(delay_s: float) -> tuple[str, Any]:
        await asyncio.sleep(delay_s)
        with lookups_for_call():
            try:
                return "window", await cards.window(DEU)
            except WindowUnread as refused:
                return "refused", refused.code

    try:
        async with asyncio.timeout(5):
            first, joined = await asyncio.gather(call(0), call(0.05))
            await asyncio.sleep(0.4)
            retry = await call(0)
    finally:
        set_definition_store(None)

    assert first == ("refused", "service_unavailable")
    assert joined == ("refused", "service_unavailable")
    assert retry == ("window", _OPEN)
    assert len(reads) == 1


@pytest.mark.parametrize(
    ("named", "code"),
    [(FrameGone(), "frame_expired"), (FrameRevoked(), "snapshot_revoked")],
    ids=["gone", "revoked"],
)
async def test_a_window_read_of_a_frame_whose_file_is_gone_refuses_as_the_chart_refuses_a_record(
    monkeypatch: pytest.MonkeyPatch, named: Any, code: str
) -> None:
    """The window read refuses a frame whose file aged out or whose dataset version is taken
    down as `record_refusal` words it, to fetch the data again with `get_data`."""

    async def gone(ref: Any, *, logger: Any) -> Any:
        del ref, logger
        return named

    _patch_mint(monkeypatch, _no_mint_record)
    monkeypatch.setattr(_legacy_named_record(), "named_record", gone)

    with pytest.raises(WindowUnread) as unread:
        await RollingCards().window(DEU)
    refused = chart._window_unread(unread.value)

    assert isinstance(refused, chart._RecordRefusedError)
    assert refused.result.refusal is not None
    assert refused.result.refusal["code"] == code
    assert refused.result.refusal["fix"]["next_step"] == "get_data"


async def test_cards_written_side_by_side_on_one_frame_share_one_window_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Window reads of one frame in flight are joined: two concurrent calls make one."""
    _patch_mint(monkeypatch, _open_mint_record_without_window)
    slow = _SlowDefinitions(0.1)
    reads = slow.reads
    set_definition_store(slow)
    cards = RollingCards()
    arguments = {"frame_ref": DEU, **_RELATIVE_TREND}

    try:
        async with asyncio.timeout(5):

            async def one() -> OpResult:
                with lookups_for_call():
                    return await run_chart(arguments, _Rolling(), rolling=cards)

            answers = await asyncio.gather(one(), one())
    finally:
        set_definition_store(None)

    assert all(answer.ok for answer in answers)
    assert len(reads) == 1


async def test_a_mint_record_store_that_is_down_refuses_to_repeat_and_one_without_the_record_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mint record is read from the store directly: a miss states no window, and any
    other failure of the store refuses `service_unavailable` with `retry_after_delay`, the
    card not being judged."""

    async def down(spec_id: str, content_version: str, *, logger: Any) -> Any:
        del spec_id, content_version, logger
        raise ConnectionError("store down")

    _patch_mint(monkeypatch, down)
    executor = _Rolling()
    arguments = {"frame_ref": DEU, **_RELATIVE_TREND}

    refused = await run_chart(arguments, executor, rolling=RollingCards())

    assert refused.refusal is not None
    assert refused.refusal["code"] == "service_unavailable"
    assert refused.refusal["retry_mode"] == RetryMode.RETRY_AFTER_DELAY
    assert executor.sent("write_component") == []

    _patch_mint(monkeypatch, _no_mint_record)
    try:
        set_definition_store(_Definitions({}))
        drawn = await run_chart(arguments, executor, rolling=RollingCards())
    finally:
        set_definition_store(None)

    assert drawn.ok, drawn.text


async def test_a_frame_with_no_mint_record_is_read_through_its_definition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed record write leaves the frame with its definition under its own `spec_id`,
    which states the window: a closed one refuses a relative period as Studio does, an
    open one draws."""
    _patch_mint(monkeypatch, _no_mint_record)
    arguments = {"frame_ref": DEU, **_RELATIVE_TREND}
    try:
        set_definition_store(_Definitions({"requested_window": _CLOSED}))
        refused = await run_chart(arguments, _Rolling(), rolling=RollingCards())
        set_definition_store(_Definitions({"requested_window": _OPEN}))
        drawn = await run_chart(arguments, _Rolling(), rolling=RollingCards())
    finally:
        set_definition_store(None)

    assert refused.refusal is not None
    assert refused.refusal["code"] == "relative_period_on_closed_window"
    assert drawn.ok, drawn.text


async def test_a_frame_with_neither_mint_record_nor_definition_refuses_a_relative_period(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The window of such a frame is unknown, so a chart stating a relative period refuses
    `frame_unavailable`, corrected by stating the window's years (`fix.argument` is
    `window`); a chart stating no relative period draws, as it needs no window."""
    _patch_mint(monkeypatch, _no_mint_record)
    executor = _Rolling()
    try:
        set_definition_store(_Definitions(None))
        with caplog.at_level(logging.WARNING, logger=rolling_cards.logger.name):
            refused = await run_chart(
                {"frame_ref": DEU, **_RELATIVE_TREND}, executor, rolling=RollingCards()
            )
        drawn = await run_chart(
            {"frame_ref": DEU, **_FIXED_TREND}, executor, rolling=RollingCards()
        )
    finally:
        set_definition_store(None)

    assert refused.refusal is not None
    assert refused.refusal["code"] == "frame_unavailable"
    assert refused.refusal["retry_mode"] == RetryMode.CORRECT_AND_RETRY
    assert refused.refusal["fix"]["argument"] == "window"
    assert any(DEU["spec_id"] in r.getMessage() for r in caplog.records)
    assert len(executor.sent("write_component")) == 1
    assert drawn.ok, drawn.text


async def test_a_card_on_a_rolling_frame_reads_no_window(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rolling `ops_` frame is held to no window, so the closed-window rule never runs
    for its card and no mint record or definition is read."""
    ref, _ = await rolling_scene.rolling()
    asked: list[Any] = []
    real = RollingCards._read_window

    async def counted(rolling: RollingCards, frame: Any) -> Any:
        asked.append(frame)
        return await real(rolling, frame)

    monkeypatch.setattr(RollingCards, "_read_window", counted)
    cards = RollingCards(surface=MCP_SURFACE)

    result = await run_chart(
        {**_EVERY_REPORTER, "frame_ref": ref.model_dump(), "window": _RELATIVE},
        _Rolling(),
        rolling=cards,
    )

    assert result.ok, result.text
    assert asked == []


async def test_a_derived_frame_that_does_not_roll_and_rests_on_one_retrieval_has_its_roots_window(
    rolling_scene: Scene,
) -> None:
    """The window of such a frame is that of the definition its one root's mint record
    names."""
    ref, recipe = await rolling_scene.fixed()
    (root,) = recipe["roots"]
    set_definition_store(_Definitions({"requested_window": _CLOSED}))
    assert read_mint_record(root).scope.get("window") is None
    executor = _Rolling()

    try:
        result = await run_chart(
            {**_FRANCE_ONLY, "frame_ref": ref.model_dump(), "window": _RELATIVE},
            executor,
            rolling=RollingCards(),
        )
    finally:
        set_definition_store(None)

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW
    assert executor.sent("write_component") == []


def _stored_bar_write(title: str, *, period: str) -> ToolResult:
    """A write's reply for a bar chart of entities at one period: the platform states no
    window in the fact summary, and the resolved component draws its `period` alone."""
    reply = _written("cmp_01M8EA9K7RHSEMB9KP4AMG1RE1", "cmw_Su0XPAJuAnbLHSi2OA4haA")
    resolved = {"component": {"title": {"text": title}, "category_axis": {"period": period}}}
    return ToolResult(
        content=reply.content, meta={**(reply.meta or {}), RESOLVED_PAYLOAD_META_KEY: resolved}
    )


async def test_a_title_naming_the_latest_period_of_a_bar_is_refused_after_its_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bar at the latest period states no window in the fact summary; its axis draws the
    period, which Studio reads as the title check's window too. `/mcp` refuses a title that
    names it after the write. The refusal names no stored card and no write token: a
    call with another title draws another chart."""
    _patch_mint(monkeypatch, _open_mint_record)
    title = "Exports in 2024"
    executor = _Rolling(written=_stored_bar_write(title, period="2024"))
    arguments: dict[str, Any] = {
        **_FRANCE_ONLY,
        "frame_ref": DEU,
        "window": _RELATIVE,
        "title": title,
    }

    result = await run_chart(arguments, executor, rolling=RollingCards())

    assert len(executor.sent("write_component")) == 1
    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    assert result.refusal["fix"] == {"period": "2024", "argument": "title"}
    assert "cmw_" not in json.dumps(result.refusal)


async def test_a_kept_frames_recipe_stays_with_it_while_other_frames_are_read(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recipe a window read needs is kept beside the frame's cached entry, so it is
    there for as long as the frame is, however many other frames are read."""
    monkeypatch.setattr(_legacy_rolling(), "MAX_FRAMES_KEPT", 3)
    ref, recipe = await rolling_scene.fixed()

    async def recipe_of(frame: FrameRef) -> Any:
        del frame
        return recipe

    monkeypatch.setattr(_legacy_rolling(), "_recipe_of", recipe_of)
    cards = _legacy_rolling().LegacyRollingReader()
    await cards.frame(ref)
    for number in range(3):
        other = {"spec_id": f"ops_{number:032x}", "content_version": f"ocv_{number:032x}"}
        await cards.frame(FrameRef.model_validate(other))
        await cards.frame(ref)

    assert cards.fixed_recipe(ref.model_dump()) == recipe


async def test_a_derived_frame_whose_recipe_is_not_held_refuses_to_repeat_and_is_not_drawn(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no recipe to read its window from, a card stating a relative period on a derived
    frame cannot be judged: `service_unavailable`, to repeat, not a card drawn unchecked."""
    ref, _ = await rolling_scene.fixed()
    monkeypatch.setattr(
        _legacy_rolling().LegacyRollingReader, "fixed_recipe", lambda self, ref: None
    )
    executor = _Rolling()

    result = await run_chart(
        {**_FRANCE_ONLY, "frame_ref": ref.model_dump(), "window": _RELATIVE},
        executor,
        rolling=RollingCards(),
    )

    assert result.refusal is not None
    assert result.refusal["code"] == "service_unavailable"
    assert executor.sent("write_component") == []


@pytest.mark.parametrize(
    ("unread", "code", "retry"),
    [
        ("recipe_not_found", "recipe_not_found", RetryMode.CORRECT_AND_RETRY),
        ("artifact_expired", "artifact_expired", RetryMode.CORRECT_AND_RETRY),
        ("recipe_frozen", "recipe_frozen", RetryMode.CORRECT_AND_RETRY),
        ("upstream_error", "service_unavailable", RetryMode.RETRY_AFTER_DELAY),
        ("not_found", "internal_error", RetryMode.DO_NOT_RETRY),
        ("forbidden", "internal_error", RetryMode.DO_NOT_RETRY),
        ("something_new", "internal_error", RetryMode.DO_NOT_RETRY),
    ],
)
async def test_a_derived_frame_dfo_apis_did_not_serve_refuses_with_the_reason_it_did_not(
    rolling_scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    unread: str,
    code: str,
    retry: Any,
) -> None:
    """Only a recipe dfo-apis does not hold (`recipe_not_found`) leaves a frame with no
    retrieval to read its window from. Another code that retrying does not mend refuses
    with its own code, to correct by stating the window's years; a deployment fault
    (`upstream_error`) refuses `service_unavailable`, to repeat; a code outside the contract
    refuses `internal_error`, not to repeat, and is logged at ERROR."""
    ref, _ = await rolling_scene.fixed()

    async def unserved(frame: FrameRef) -> None:
        raise DerivedUnread(code=unread, retryable=False, detail=frame.spec_id)

    monkeypatch.setattr(_legacy_rolling(), "derived_recipe", unserved)

    with caplog.at_level(logging.ERROR, logger=chart.logger.name):
        result = await run_chart(
            {**_FRANCE_ONLY, "frame_ref": ref.model_dump(), "window": _RELATIVE},
            _Rolling(),
            rolling=RollingCards(),
        )

    assert result.refusal is not None
    assert result.refusal["code"] == code
    assert result.refusal["retry_mode"] == retry
    assert (code == "internal_error") is any(
        r.levelno == logging.ERROR and unread in r.getMessage() for r in caplog.records
    )


async def test_a_derived_frame_dfo_apis_holds_no_recipe_of_has_no_window_to_read(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recipe dfo-apis does not hold (`DerivedUnread` that is not retryable) leaves the
    frame resting on no retrieval, so its window is unknown: a card stating a relative
    period refuses `recipe_not_found` to correct by stating the years, and one stating years is drawn,
    needing no window. A frame whose read may succeed on a repeat refuses pending
    instead."""
    ref, _ = await rolling_scene.fixed()

    async def unheld(frame: FrameRef) -> None:
        raise DerivedUnread(code="recipe_not_found", retryable=False, detail=frame.spec_id)

    monkeypatch.setattr(_legacy_rolling(), "derived_recipe", unheld)
    cards = RollingCards()
    executor = _Rolling()
    arguments = {**_FRANCE_ONLY, "frame_ref": ref.model_dump()}

    refused = await run_chart({**arguments, "window": _RELATIVE}, executor, rolling=cards)
    drawn = await run_chart(
        {**arguments, "window": {"start": "2019", "end": "2022"}}, executor, rolling=cards
    )

    assert refused.refusal is not None
    assert refused.refusal["code"] == "recipe_not_found"
    assert refused.refusal["retry_mode"] == RetryMode.CORRECT_AND_RETRY
    assert refused.refusal["fix"]["argument"] == "window"
    assert drawn.ok, drawn.text
    assert len(executor.sent("write_component")) == 1


@pytest.mark.parametrize(
    ("fault", "states", "outcome"),
    [
        pytest.param("record", None, "refused", id="record-nothing-else-states-it"),
        pytest.param("record", _OPEN, "drawn", id="record-definition-under-the-frame-states-it"),
        pytest.param("identity", None, "refused", id="definition-identity-nothing-else"),
        pytest.param("not-json", None, "refused", id="definition-not-json-nothing-else"),
        pytest.param("not-object", None, "refused", id="definition-json-array-nothing-else"),
        pytest.param(
            "not-object", _OPEN, "drawn", id="definition-json-array-scope-window-states-it"
        ),
        pytest.param("identity", _OPEN, "drawn", id="definition-identity-scope-window-states-it"),
    ],
)
async def test_a_stored_object_that_fails_its_integrity_check_refuses_unless_another_states_the_window(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fault: str,
    states: dict[str, Any] | None,
    outcome: str,
) -> None:
    """A mint record that fails its integrity check, a definition that does not hash to its
    id, and definition bytes that are not JSON or not a JSON object give the same fault on every read and are
    logged at ERROR. A card stating a relative period is drawn when another object states
    the window (the definition under the frame's `spec_id`, or the record's `scope.window`)
    and otherwise refused `frame_integrity_failed`, to correct by stating the window."""
    if fault == "record":

        async def corrupt(spec_id: str, content_version: str, *, logger: Any) -> Any:
            del logger
            raise FrameIntegrityError(
                FrameRef(spec_id=spec_id, content_version=content_version), reason="bad"
            )

        _patch_mint(monkeypatch, corrupt)
        set_definition_store(_Definitions({"requested_window": states} if states else None))
    else:

        async def record(spec_id: str, content_version: str, *, logger: Any) -> Any:
            del spec_id, content_version, logger
            return _record({"window": states} if states else {})

        _patch_mint(monkeypatch, record)
        set_definition_store(_BrokenDefinitions(fault))
    executor = _Rolling()

    try:
        with caplog.at_level(logging.ERROR, logger=rolling_cards.logger.name):
            result = await run_chart(
                {"frame_ref": DEU, **_RELATIVE_TREND}, executor, rolling=RollingCards()
            )
    finally:
        set_definition_store(None)

    assert [r.levelno for r in caplog.records if r.name == rolling_cards.logger.name] == [
        logging.ERROR
    ]
    if outcome == "drawn":
        assert result.ok, result.text
        assert len(executor.sent("write_component")) == 1
    else:
        assert result.refusal is not None
        assert result.refusal["code"] == "frame_integrity_failed"
        assert result.refusal["retry_mode"] == RetryMode.CORRECT_AND_RETRY
        assert result.refusal["fix"]["argument"] == "window"
        assert executor.sent("write_component") == []


async def _open_mint_record_without_window(
    spec_id: str, content_version: str, *, logger: Any
) -> Any:
    """A mint record naming a definition, with no `scope.window` of its own."""
    del spec_id, content_version, logger
    return _record({})


class _BrokenDefinitions:
    """A definition store whose definition does not hash to its id, or is not JSON."""

    def __init__(self, fault: str) -> None:
        self.fault = fault

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition:
        if self.fault == "identity":
            raise IdentityMismatch(expected_spec_id=spec_id, actual_spec_id="spec_other")
        body = b"[]" if self.fault == "not-object" else b"not json"
        return StoredDefinition(
            spec_id=spec_id, schema_version=schema_version, canonical_bytes=body
        )


async def test_a_chart_over_the_cap_on_a_rolling_frame_is_refused_before_any_write(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Studio cuts no select over the cap on a rolling frame, since a list of the largest
    values picked today would not follow a period that moves. `/mcp` refuses it
    `show_over_cap` with no write."""
    admit(monkeypatch, dataclasses.replace(LIMITS, line_chart_series=2))
    _serve_derived(monkeypatch, "reporter", list(REPORTERS), STAT_VAR)
    ref, _ = await rolling_scene.rolling()
    cards = RollingCards(surface=MCP_SURFACE)
    arguments = {"frame_ref": ref.model_dump(), "recipe": "trend", "compare": "reporter"}
    executor = _Rolling()

    refused = await run_chart(arguments, executor, rolling=cards)

    assert refused.refusal is not None
    assert refused.refusal["code"] == "show_over_cap"
    assert refused.refusal["fix"]["argument"] == "show"
    assert [tool for tool, _ in executor.calls if tool == "write_component"] == []


async def test_a_frame_whose_view_rolls_is_not_cut_though_its_recipe_cannot_be_read() -> None:
    """Studio reads whether a frame rolls from its `describe_frame` view. An `ops_` frame
    whose view rolls and whose recipe dfo-apis does not hold (`DerivedUnread` that is not
    retryable) is refused over the cap, its rows counting thirty providers, as Studio
    refuses it, though `RollingCards.frame` finds it fixed."""
    frame = {"spec_id": "ops_" + "a" * 32, "content_version": "ocv_" + "a" * 32}
    view = {
        "rolling": True,
        "dimensions": [
            {"name": "financingProvider", "values": _MEMBERS, "total_count": len(_MEMBERS)},
            {"name": "stat_var", "values": [ODA], "total_count": 1},
        ],
        "coverage": ["2015", "2020"],
        "series_count": len(_MEMBERS),
    }
    executor = _Answers(
        describe_frame=[
            ToolResult(
                content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
            )
        ]
    )

    async def unheld(ref: FrameRef) -> None:
        raise DerivedUnread(code="recipe_not_found", retryable=False, detail=ref.spec_id)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_legacy_rolling(), "derived_recipe", unheld)
        _serve_derived(patch, "financingProvider", _MEMBERS, ODA)
        result = await run_chart(
            {"frame_ref": frame, "recipe": "trend"},
            executor,
            rolling=RollingCards(),
        )

    assert result.refusal is not None
    assert result.refusal["code"] == "show_over_cap"
    assert executor.tools() == ["describe_frame"]


_PARITY_WINDOWS = {
    "relative": {"start": {"anchor": "latest", "offset": -3}, "end": LATEST},
    "fixed": {"start": "2019", "end": "2022"},
}


_PARITY_DEFINITIONS = {"none": None, "open": _OPEN, "closed": _CLOSED}


async def _parity_frame(
    shape: str, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """The frame of one parity case, with the fault its shape stands for in place."""
    if shape in {"bare_spec", "bare_spec_missing"}:
        return {"spec_id": DEU["spec_id"]}
    if shape == "extra_key":
        return {**DEU, "label": "Aid"}
    if shape not in {"rolling", "derived", "unheld", "unread"}:
        return dict(DEU)
    if shape == "rolling":
        ref, _ = await scene.rolling()
        return ref.model_dump()
    ref, _ = await scene.fixed()
    if shape == "unheld":

        async def unheld(frame: FrameRef) -> None:
            raise DerivedUnread(code="recipe_not_found", retryable=False, detail=frame.spec_id)

        monkeypatch.setattr(_legacy_rolling(), "derived_recipe", unheld)
    if shape == "unread":

        async def unread(frame: FrameRef) -> None:
            raise DerivedUnread(code="artifact_expired", retryable=False, detail=frame.spec_id)

        monkeypatch.setattr(_legacy_rolling(), "derived_recipe", unread)
    return ref.model_dump()


# Refusals when no stored object can state a relative window.
_PARITY_UNKNOWN = {
    "unheld": "recipe_not_found",
    "unread": "artifact_expired",
    "both_missing": "frame_unavailable",
    "integrity": "frame_integrity_failed",
}


# Shapes whose record states the window without a stored definition.
_PARITY_SCOPE_ONLY = frozenset({"persist_failed", "record_named"})


def _parity_expected(shape: str, period: str, definition: str, *, apis: bool) -> str | None:
    """The code both surfaces refuse a parity case with, `None` for a write sent. dfo-apis'
    manifest of the dataset version a record names (`apis`) answers where the definition
    store misses, so it states the window of a frame whose definition the store lost. With
    no record there is no version to ask for, and a derived frame whose recipe dfo-apis
    does not serve has no root; neither is mended. A version dfo-apis does not hold refuses
    with its code when the record's scope states no window."""
    if period != "relative" or shape in {"rolling", "bare_spec_missing"}:
        return None
    stated = _PARITY_DEFINITIONS[definition]
    if shape in _PARITY_UNKNOWN:
        return _PARITY_UNKNOWN[shape]
    if not apis and shape in _PARITY_SCOPE_ONLY and stated is None:
        return "snapshot_not_found"
    return HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW if stated == _CLOSED else None


@pytest.mark.parametrize("apis", [True, False], ids=["apis-holds", "apis-lacks"])
@pytest.mark.parametrize(
    "shape",
    [
        "fixed",
        "rolling",
        "derived",
        "unheld",
        "unread",
        "integrity",
        "integrity_definition",
        "record_missing",
        "record_named",
        "both_missing",
        "persist_failed",
        "bare_spec",
        "bare_spec_missing",
        "extra_key",
    ],
)
@pytest.mark.parametrize("period", list(_PARITY_WINDOWS))
@pytest.mark.parametrize("definition", list(_PARITY_DEFINITIONS))
async def test_studio_and_mcp_admit_a_card_the_same_way(
    rolling_scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    shape: str,
    period: str,
    definition: str,
    apis: bool,
) -> None:
    """The same frame, intent and stored objects go through Studio's `McpExecutor` and the
    public chart's `_Run.write` with recording fakes for the platform. Both read the window
    from the mint record, the definition store and, where the store misses, dfo-apis'
    manifest of the version the record names (`RollingCards.window`), which a shape leaves
    whole or with a fault (`persist_failed`: the definition was never stored, so the
    record's `scope.window` and dfo-apis state it). `bare_spec` passes a `spec_` id with
    no version, judged by its own stored definition, which `bare_spec_missing` lacks, and
    `extra_key` a pair with another key, judged on its pair. Both send the same arguments
    or refuse with the same code; their whole answers differ by wording. Deadlines and
    holds are `/mcp`'s own contract and are not compared."""
    stated = _PARITY_DEFINITIONS[definition]
    frame = await _parity_frame(shape, rolling_scene, monkeypatch)
    intent = {
        "type": "line_chart",
        "frame_ref": frame,
        "select": {"stat_var": STAT_VAR, "reporter": list(REPORTERS)},
        "window": _PARITY_WINDOWS[period],
        "title": "Growth",
    }
    view = (await _Rolling().call("describe_frame", {"frame_ref": frame})).text
    view_body = json.loads(view)

    if shape in {"record_missing", "record_named", "both_missing"}:
        _patch_mint(monkeypatch, _no_mint_record)
        if shape == "record_named":
            # The store holds none, and dfo-apis names the record, as it does for a frame
            # whose record the store lost.

            async def named(ref: Any, *, logger: Any) -> Any:
                del ref, logger
                return _record({"window": stated} if stated else {})

            monkeypatch.setattr(_legacy_named_record(), "named_record", named)
    elif shape in {"integrity", "integrity_definition"}:

        async def corrupt(spec_id: str, content_version: str, *, logger: Any) -> Any:
            del logger
            raise FrameIntegrityError(
                FrameRef(spec_id=spec_id, content_version=content_version), reason="bad"
            )

        _patch_mint(monkeypatch, corrupt)
    else:

        async def record(spec_id: str, content_version: str, *, logger: Any) -> Any:
            del spec_id, content_version, logger
            return _record({"window": stated} if stated else {})

        _patch_mint(monkeypatch, record)
    held = shape not in {
        "both_missing",
        "integrity",
        "persist_failed",
        "record_named",
        "bare_spec_missing",
    }
    set_definition_store(WindowDefinitions(stated, held=held))
    set_record_lookup(apis_definitions(stated, held=apis))

    try:
        # Studio.
        studio_sent: list[dict[str, Any]] = []
        studio = McpExecutor(settings=Settings(), rolling_cards=RollingCards())

        async def frame_view(_: Any) -> Any:
            return view_body

        async def stored(_: Any) -> None:
            return None

        async def retried(tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
            studio_sent.append(args)
            return {"outcome": "sent"}

        monkeypatch.setattr(studio, "_frame_view", frame_view)
        monkeypatch.setattr(studio, "_stored_component", stored)
        monkeypatch.setattr(studio, "_retried", retried)
        studio_answer = await studio(tool="write_component", args={"intent": intent})

        # `/mcp`.
        mcp_executor = _Rolling()
        cards = RollingCards(surface=MCP_SURFACE)
        run = chart._Run(executor=readers.ReadOnce(mcp_executor), rolling=cards)
        try:
            await run.write({"intent": intent})
            mcp_answer: tuple[str, Any] = ("sent", mcp_executor.sent("write_component"))
        except revise_.ChildRefusedError as refused:
            assert refused.result.child is not None
            mcp_answer = ("refused", refused.result.child.code)
    finally:
        set_definition_store(None)
        await reset_record_lookup()

    if studio_answer.get("outcome") == "refusal":
        studio_result: tuple[str, Any] = ("refused", studio_answer["refusal"]["code"])
    else:
        studio_result = ("sent", list(studio_sent))
    assert mcp_answer == studio_result
    expected = _parity_expected(shape, period, definition, apis=apis)
    assert studio_result == (("sent", studio_sent) if expected is None else ("refused", expected))


@pytest.mark.parametrize("latest", [False, True], ids=["fixed-periods", "latest-periods"])
@pytest.mark.parametrize("rolling", [True, False], ids=["rolling-frame", "fixed-frame"])
async def test_studio_and_mcp_cut_an_over_cap_compare_on_the_same_frames(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch, rolling: bool, latest: bool
) -> None:
    """A compare past the cap may be cut to its largest members on a frame whose period
    does not move (Studio's `decide`), and `/mcp` cuts and writes it. Neither cuts a
    rolling frame, nor a chart counting its periods from the latest data (Studio's
    `latest_periods`, `/mcp`'s relative window): both refuse it `show_over_cap` before
    any write, once its rows count more members than it draws. A window counted from
    the latest on a rolling frame is left uncounted, so both write it as asked."""
    admit(monkeypatch, dataclasses.replace(LIMITS, line_chart_series=2))
    _serve_derived(monkeypatch, "reporter", list(REPORTERS), STAT_VAR)
    ref, _ = await rolling_scene.rolling() if rolling else await rolling_scene.fixed()
    frame = ref.model_dump()
    view = {
        "rolling": rolling,
        "dimensions": [{"name": "reporter", "values": [], "plural": True, "total_count": 30}],
    }
    request = ChartRequest(
        type="line_chart", select={}, window=latest_window(3) if latest else None
    )
    studio = _studio_decides(request, view, rolls=rolling)
    studio_cuts = isinstance(studio, Reads) and studio.query.cuts
    uncounted = rolling and latest
    executor = _Rolling()
    arguments: dict[str, Any] = {"frame_ref": frame, "recipe": "trend", "compare": "reporter"}
    if latest:
        arguments["window"] = _RELATIVE

    result = await run_chart(
        arguments,
        executor,
        rolling=RollingCards(surface=MCP_SURFACE),
    )

    written = any(tool == "write_component" for tool, _ in executor.calls)
    refused_over_cap = result.refusal is not None and result.refusal["code"] == "show_over_cap"
    assert isinstance(studio, ChartIntent) == uncounted
    assert (studio_cuts or uncounted) == written
    assert written != refused_over_cap


async def test_a_show_over_the_cap_on_a_pending_recipe_is_refused_with_no_offer(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trend whose `show` names ten reporters, more than it draws, is refused
    `show_over_cap` whether or not its frame rolls. Whether it rolls decides only the
    offer to leave `show` out, so the recipe is read once; here the read is withheld,
    so the refusal makes no offer, and the caller is not told to wait."""
    ref, _ = await rolling_scene.rolling()
    reads: list[FrameRef] = []

    async def unread(frame: FrameRef) -> None:
        reads.append(frame)
        raise DerivedUnread(code="upstream_error", retryable=True, detail=frame.spec_id)

    monkeypatch.setattr(_legacy_rolling(), "derived_recipe", unread)
    reporters = [f"country/R{n:02d}" for n in range(12)]
    view = {
        "dimensions": [
            {"name": "stat_var", "values": [STAT_VAR], "total_count": 1},
            {"name": "reporter", "values": reporters, "total_count": 12},
        ],
        "coverage": ["2019", "2022"],
        "series_count": 12,
    }
    executor = _Answers(
        describe_frame=[
            ToolResult(
                content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
            )
        ]
    )

    result = await run_chart(
        {
            "frame_ref": ref.model_dump(),
            "recipe": "trend",
            "compare": "reporter",
            "show": reporters[:10],
        },
        executor,
        rolling=RollingCards(),
    )

    assert result.code == "show_over_cap"
    # Whether leaving show out would cut is not known, so it is not offered.
    assert "leave show out" not in (result.refusal or {})["message"]
    assert len(reads) == 1


def _reporters_view(count: int) -> ToolResult:
    """`describe_frame`'s view of a frame of `count` reporters, which does not say
    whether the frame rolls."""
    reporters = [f"country/R{n:02d}" for n in range(count)]
    view = {
        "dimensions": [
            {"name": "stat_var", "values": [STAT_VAR], "total_count": 1},
            {"name": "reporter", "values": reporters, "total_count": count},
        ],
        "coverage": ["2019", "2022"],
        "series_count": count,
    }
    return ToolResult(
        content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
    )


async def test_a_list_over_the_cap_on_a_frame_whose_recipe_rolls_offers_no_cut(
    rolling_scene: Scene,
) -> None:
    """A trend whose `show` names ten reporters, on a frame whose recipe alone says it
    rolls, is refused `show_over_cap`, and leaving `show` out is not offered, since a
    frame that rolls is not cut."""
    ref, _ = await rolling_scene.rolling()
    reporters = [f"country/R{n:02d}" for n in range(12)]
    executor = _Answers(describe_frame=[_reporters_view(12)])

    result = await run_chart(
        {
            "frame_ref": ref.model_dump(),
            "recipe": "trend",
            "compare": "reporter",
            "show": reporters[:10],
        },
        executor,
        rolling=RollingCards(surface=MCP_SURFACE),
    )

    assert result.code == "show_over_cap"
    assert "leave show out" not in (result.refusal or {})["message"]


async def test_a_listed_bar_on_a_rolling_frame_is_not_pinned(rolling_scene: Scene) -> None:
    """A ranked bar of the three reporters of a frame whose recipe rolls is written with
    no window, since a period pinned today would not follow the frame."""
    ref, _ = await rolling_scene.rolling()
    executor = _Rolling()

    result = await run_chart(
        {"frame_ref": ref.model_dump(), "recipe": "ranked_bar", "compare": "reporter"},
        executor,
        rolling=RollingCards(surface=MCP_SURFACE),
    )

    assert result.ok, result.text
    [write] = executor.sent("write_component")
    assert "window" not in write["intent"]


async def test_a_select_refused_for_its_shape_reads_no_recipe(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A headline asked for its change on a frame of three reporters, each of its own
    recipient, binds its reporter, which names each series, and leaves the recipients
    unbound, a shape the platform refuses for a stat card. It is refused for that before
    its recipe, here still pending, is read."""
    ref, _ = await rolling_scene.rolling()
    reads: list[Any] = []

    async def unread(frame: FrameRef) -> None:
        reads.append(frame)
        raise DerivedUnread(code="upstream_error", retryable=True, detail=frame.spec_id)

    monkeypatch.setattr(_legacy_rolling(), "derived_recipe", unread)
    view = {
        "dimensions": [
            {"name": "stat_var", "values": [STAT_VAR], "total_count": 1},
            {"name": "reporter", "values": list(REPORTERS), "total_count": 3, "plural": True},
            {
                "name": "recipient",
                "values": ["country/A", "country/B", "country/C"],
                "total_count": 3,
                "plural": True,
            },
        ],
        "coverage": ["2019", "2022"],
        "series_count": 3,
    }
    executor = _Answers(
        describe_frame=[
            ToolResult(
                content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
            )
        ]
    )

    result = await run_chart(
        {
            "frame_ref": ref.model_dump(),
            "recipe": "headline",
            "compare": "reporter",
            "show": [FRANCE],
        },
        executor,
        rolling=RollingCards(),
    )

    assert result.code == "select_invalid"
    assert reads == []


async def test_a_headline_on_a_frame_whose_recipe_is_pending_is_told_to_wait(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A headline asked for its change reads whether its frame rolls. The recipe read
    fails in a way a retry may mend, and that refusal reaches the caller as it is:
    `rolling_replay_pending`, with its wait."""
    ref, _ = await rolling_scene.rolling()

    async def unread(frame: FrameRef) -> None:
        raise DerivedUnread(code="upstream_error", retryable=True, detail=frame.spec_id)

    monkeypatch.setattr(_legacy_rolling(), "derived_recipe", unread)
    executor = _Rolling()

    result = await run_chart(
        {
            "frame_ref": ref.model_dump(),
            "recipe": "headline",
            "compare": "reporter",
            "show": [FRANCE],
        },
        executor,
        rolling=RollingCards(),
    )

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert result.refusal["retry_after_s"] == rolling_cards.CALLER_WAIT_RETRY_S


async def test_a_derived_frame_over_a_typed_retrieval_is_cut_with_no_kinds_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/mcp`'s `get_data` always asks for the type columns
    (`test_combined_mcp.test_a_public_get_data_always_asks_for_the_type_columns`), so
    its frame's rows carry each provider's kind. dfo-apis' analysis engine keeps them
    through an aggregate by provider, so a trend of twelve providers on the derived
    frame, ten of them parties and two totals, is cut to the largest eight parties from
    its own rows, with no `get_data` call."""
    from harness.cards.frames.legacy.derived import DerivedFile  # noqa: PLC0415

    members = [f"donor/{n:02d}" for n in range(12)]
    fetched = Frame.build(
        role_keys=["financingProvider", _KIND],
        rows=[
            {
                "stat_var": ODA,
                "financingProvider": member,
                _KIND: "party" if n < 10 else "total",
                "time_period": str(year),
                "value": float(n + 1),
                "unit": "USDollar",
            }
            for n, member in enumerate(members)
            for year in range(2015, 2023)
        ],
    )
    summed = run_aggregate(
        fetched, group_by=["financingProvider", "time_period"], aggregation="sum"
    ).frame
    rows = [row | {"unit": row["unit"]["ref"]} for row in summed.table.to_pylist()]
    assert {row[_KIND] for row in rows} == {"party", "total"}
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    served = DerivedFile(data=buffer.getvalue(), num_rows=len(rows), rank_positions=False)

    async def derived(_: FrameRef) -> DerivedFile:
        return served

    monkeypatch.setattr(frame_rows, "derived_file", derived)
    executor = _KindsAnswers(
        describe_frame=[_view(members, coverage=["2015", "2022"])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {"frame_ref": _DERIVED_KIND_FRAME, "recipe": "trend", "compare": "financingProvider"},
        executor,
    )

    assert result.ok, result.text
    assert VERSION_TYPES_TOOL not in executor.tools()
    (written,) = [arguments for tool, arguments in executor.calls if tool == "write_component"]
    assert written["intent"]["select"]["financingProvider"] == members[9:1:-1]


@pytest.mark.parametrize(
    ("frame", "record", "served", "offered"),
    [
        (DEU, DEFAULT_MINT_OPTIONS, _PARTY_KINDS, True),
        (DEU, DEFAULT_MINT_OPTIONS, {**_PARTY_KINDS, _MEMBERS[11]: "untyped"}, True),
        (DEU, None, _PARTY_KINDS, True),
        (_DERIVED_KIND_FRAME, None, None, False),
        (_DERIVED_KIND_FRAME, None, _PARTY_KINDS, True),
    ],
    ids=[
        "dataset",
        "dataset-untyped-largest",
        "dataset-no-record",
        "derived-no-kinds",
        "derived-kinds",
    ],
)
async def test_every_cut_a_refusal_offers_is_drawn(
    monkeypatch: pytest.MonkeyPatch,
    frame: dict[str, str],
    record: Mapping[str, Any] | None,
    served: Mapping[str, str] | None,
    offered: bool,
) -> None:
    """A trend whose `show` names ten of twelve providers is refused `show_over_cap`,
    which offers leaving `show` out only where the chart is then cut: on a dataset
    frame, whose dataset is read again with kinds, with a mint record or none, an
    `untyped` provider left out as another kind, and on a derived frame whose rows carry
    kinds. A derived frame whose rows carry none is not offered it. Each offer, taken,
    draws the cut."""
    store = InMemoryMaterialisationStore()
    trace = MaterialisationTrace(upstream_trace={"graph_revision": "rev_test", "facets": []}, **DEU)
    derived = frame["spec_id"].startswith("ops_")
    if not derived:
        if record is None:
            await store.put(FrameRef(**DEU), frame=_twelve(None), trace=trace, writer="tests")
        else:
            await hold_root(
                store, FrameRef(**DEU), frame=_twelve(None), trace=trace, options=record
            )
        await store.put(
            FrameRef(**_KINDS_SERVED), frame=_twelve(served), trace=trace, writer="tests"
        )
    else:
        from harness.cards.frames.legacy.derived import DerivedFile  # noqa: PLC0415

        rows = _twelve(served).table.to_pylist()
        buffer = io.BytesIO()
        pq.write_table(pa.Table.from_pylist([row | {"unit": "USDollar"} for row in rows]), buffer)
        file = DerivedFile(data=buffer.getvalue(), num_rows=len(rows), rank_positions=False)

        async def derived_file(_: FrameRef) -> DerivedFile:
            return file

        monkeypatch.setattr(frame_rows, "derived_file", derived_file)
    view = _view(_MEMBERS[:12], coverage=["2015", "2022"])
    if derived and served:
        listed = json.loads(view.content[0].text)
        listed["dimensions"].append({"name": _KIND, "values": ["party"], "total_count": 1})
        view = ToolResult(
            content=[TextContent(type="text", text=json.dumps(listed))], structured_content=listed
        )
    arguments = {"frame_ref": frame, "recipe": "trend", "compare": "financingProvider"}

    set_store(store)
    try:
        refused = await run_chart(
            {**arguments, "show": _MEMBERS[:10]}, _KindsServed(describe_frame=[view])
        )
        executor = _KindsServed(describe_frame=[view], write_component=[_WROTE])
        drawn = await run_chart(arguments, executor)
    finally:
        set_store(None)

    assert refused.code == "show_over_cap"
    assert ("leave show out" in (refused.refusal or {})["message"]) is offered
    assert drawn.ok is offered, drawn.text
    if offered:
        cut = _write_of(executor)["intent"]["select"]["financingProvider"]
        largest = 10 if served and served[_MEMBERS[11]] == "untyped" else 11
        assert cut == _MEMBERS[largest : largest - 8 : -1]


async def test_a_chart_reads_its_dataset_frames_record_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trend of twelve providers on a dataset frame whose rows carry no kinds reads
    the frame's mint record once in the call, for the check that the frame is still
    held; the kinds read for its cut reads none and sends one `get_data` call."""
    store = await _twelve_providers_held()
    read = record_verdict.frame_mint_record
    asked: list[tuple[str, str]] = []

    async def counted(spec_id: str, content_version: str, **kwargs: Any) -> Any:
        asked.append((spec_id, content_version))
        return await read(spec_id, content_version, **kwargs)

    monkeypatch.setattr(record_verdict, "frame_mint_record", counted)
    executor = _KindsAnswers(
        describe_frame=[_view(_MEMBERS[:12], coverage=["2015", "2022"])],
        write_component=[_WROTE],
    )

    set_store(store)
    try:
        await run_chart(
            {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider"},
            executor,
            rolling=RollingCards(),
        )
    finally:
        set_store(None)

    assert asked == [(DEU["spec_id"], DEU["content_version"])]
    assert executor.tools().count(VERSION_TYPES_TOOL) == 1
