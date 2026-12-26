"""`chart` and `describe` on `/mcp` (`harness.public_mcp.tools.chart`,
`harness.public_mcp.tools.describe`).

The chart cases replay recorded dfo replies:
`fixtures/public_mcp/public_mcp_chart_replies.json` holds
the `describe_frame` and `write_component` replies deployed dev's analysis and
presentation tools gave
to charts of Ethiopia's and Kenya's ODA, keyed by tool and arguments. A call with no recording
fails the test, so a changed expansion shows as the call it now sends.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import gc
import io
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol, cast

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from analysis_mcp.digest.shared import LEAD_CHARS, cell_label, key_text
from analysis_mcp.runner.derived import (
    DerivedUnread,
    RunnerClient,
    read_graph_nodes,
    runner_holder,
)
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
from common.materialisation.records.record_verdict import lookups_for_call, verdict_of
from common.materialisation.store import FrameIntegrityError
from common.materialisation.stores import holder
from common.materialisation.stores.holder import StoreUnread, set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.mcp.echoed_text import MAX_LABEL_CHARS
from common.mcp.meta_keys import (
    COMPONENT_META_KEY,
    COMPONENT_REPLY_META_KEY,
    MOVES_META_KEY,
    RESOLVED_PAYLOAD_META_KEY,
    STEPS_META_KEY,
    VIEW_SHELL_META_KEY,
    VIEW_STATE_META_KEY,
)
from common.mcp.refusal import RefusalEnvelope, RetryMode
from common.mcp.refusal_result import refusal_result
from common.reading.breakdown_labels import NODE_BATCH_DCIDS, label_cells
from common.service.call_limit import CallDeadline, use_call_deadline
from common.service.caller import MCP_SURFACE
from common.service.row_budget import RowBudget
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.identity import IdentityMismatch
from data_mcp.definitions.protocol import DefinitionStoreUnavailable, StoredDefinition
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.deadline import current_call_budget
from dfo_analysis_engine.engine.aggregate import run_aggregate
from dfo_frame_grammar import Frame
from fastmcp import Client
from fastmcp.tools.base import ToolResult
from harness.cards.charts import intent as chart_intent
from harness.cards.charts import read_protocol
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.binding import (
    FrameColumns,
    chart_draws,
    frame_latest_shared_period,
    window_periods,
)
from harness.cards.charts.cuts import NO_RECORD, CardRecord, Cut, CutTitle, Ranking
from harness.cards.charts.facts import (
    ChartFacts,
    ChartIntent,
    ChartRefusal,
    ChartRequest,
    Placement,
    Reads,
    latest_window,
    previous_period,
)
from harness.cards.charts.rows import PlacementQuery
from harness.cards.frames import derived as derived_frames
from harness.cards.frames.derived import DerivedFile, PlanRanking
from harness.cards.rolling import cards as rolling_cards
from harness.cards.rolling.cards import RollingCards, WindowUnread, holds_relative_period
from harness.pipeline.contracts import HarnessCode, harness_refusal
from harness.public_mcp import combined as combined_mcp
from harness.public_mcp.catalogue import (
    CHART,
    DESCRIBE_SCHEMA,
    Catalogue,
    read_catalogue,
    recipe_caps,
)
from harness.public_mcp.combined import CHILDREN, build_combined_mcp
from harness.public_mcp.ops import answers as answers_
from harness.public_mcp.ops.answers import public_refusal, refused_op
from harness.public_mcp.ops.executor import OpResult, op_result
from harness.public_mcp.ops.refusals import LISTED_MOST, UNMAPPED, ChildRefusal, public_message
from harness.public_mcp.server.admission import ExternalCallBudget, external_deadline_s
from harness.public_mcp.server.middleware import public_tool, shape_result
from harness.public_mcp.tools.chart import readers, words
from harness.public_mcp.tools.chart import reply as reply_
from harness.public_mcp.tools.chart import revise as revise_
from harness.public_mcp.tools.chart import run as chart
from harness.public_mcp.tools.chart.reply import (
    NO_SHOW_CLAUSE,
    ROWS_ABSENT_CLAUSE,
    ROWS_FROM_EXPORT_CLAUSE,
    STEP_NO_VIEW,
    STEP_NO_VIEW_ROWS,
    STEP_NO_VIEW_TABLE,
    STEP_NOT_SHOWN,
    UNKNOWN_CLIENT_CLAUSE,
    VALUES_FROM_DESCRIBE_CLAUSE,
    VALUES_HERE_CLAUSE,
    Action,
)
from harness.public_mcp.tools.chart.run import (
    ChartTool,
    answer_text,
    chart_handler,
    run_chart,
)
from harness.public_mcp.tools.describe import DescribeTool, describe_ref
from harness.public_mcp.tools.steps import run as steps_run
from harness.public_mcp.tools.steps.labels import ReadLabels, resolve_labels
from harness.public_mcp.tools.steps.run import RunStepsTool, run_steps
from harness.settings import Settings
from harness.studio.clients.executor import McpExecutor
from harness.studio.edit import decide
from harness.tools import budgets
from mcp.types import ImageContent, TextContent
from presentation_mcp.assembler.contract import FRAME_NOTE_KEY, ChartLimits, Refusal
from presentation_mcp.assembler.refusals import rebuilt_note
from presentation_mcp.charts.chart_image import chart_svg
from presentation_mcp.projection.projection import KIND_WORDS
from presentation_mcp.server import app_meta
from presentation_mcp.tools import ViewSupport, _refusal_result, _write_result
from testkit.harness.chart_limits import LIMITS, admit

from ...support import drawn_cards
from ...support.cards.chart_binding import (
    COVERAGES,
)
from ...support.cards.recipe_replay import (
    Scene,
)
from ...support.cards.rolling_cards import (
    Platform,
    Replays,
    WindowDefinitions,
    apis_definitions,
    one_reporter_ahead,
)
from ...support.public_mcp.public_mcp_server import envelope_of
from ...support.public_mcp.refusal_leaves import unstated
from ...support.replay_support import REPORTERS, STAT_VAR
from ...support.resolved_revision import resolved_revision
from ...support.runner_frames import hold_root

# The most series or bars each recipe draws under the suite's admitted limits.
CAPS = recipe_caps(LIMITS)

TOKEN = "test-token"
_FIXTURES = Path(__file__).parents[2] / "fixtures"
_REPLIES = json.loads((_FIXTURES / "public_mcp" / "public_mcp_chart_replies.json").read_text())
# presentation-mcp's recorded `describe_component` result, whose shape a stored chart's
# read takes here.
_DESCRIBED = json.loads(
    (
        Path(__file__).resolve().parents[4]
        / "presentation-mcp/tests/fixtures/describe_component_result.json"
    ).read_text()
)

ODA = "dcid:Amount_FinancialFlow_Net_Disbursement_DAC2aAidType206_Nominal"
LATEST = {"anchor": "latest", "offset": 0}
DEU = {
    "spec_id": "spec_54d534ba9339c9ba2ccb2caeee849b89",
    "content_version": "cv_ba37fd68cfe5f18d362d0634e1433f10",
}
GBR = {
    "spec_id": "spec_43a4309be8c530ec96066fb6dd1d179d",
    "content_version": "cv_5a2c79750e5f02c1a8e79be04353db5a",
}
KEN_ALL = {
    "spec_id": "spec_28638d32538a8783857fafd607ea9249",
    "content_version": "cv_60bd2ec31d8bad9e41d53ff408e82652",
}
# Ethiopia's five largest donors in 2022, a `rank` result.
TOP_FIVE = {
    "spec_id": "ops_8d23d7e58c44c75a73d547b32fa7d6b3",
    "content_version": "ocv_f355d7a9eece3db8384ea0114eb056f4",
}
DEU_TREND_ARGS = {"frame_ref": DEU, "recipe": "trend", "title": "Germany's ODA to Kenya"}
DEU_TREND = {
    "type": "line_chart",
    "frame_ref": DEU,
    "select": {"stat_var": ODA},
    "title": "Germany's ODA to Kenya",
}


@pytest.fixture(autouse=True)
def _chart_refusals_state_their_fix(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The leaf rule of `harness.public_mcp.ops.refusals` for the chart's own refusals:
    every `ChartRefusalError` a test here raises states each value its `fix` holds, since
    `/mcp` shows a model the message alone."""
    raised: list[tuple[str, str, list[tuple[str, Any]]]] = []
    original = words.ChartRefusalError.__init__

    def checked(
        self: words.ChartRefusalError, code: str, message: str, *args: Any, **kwargs: Any
    ) -> None:
        original(self, code, message, *args, **kwargs)
        if missing := unstated(self.message, self.fix):
            raised.append((str(code), self.message, missing))

    monkeypatch.setattr(words.ChartRefusalError, "__init__", checked)
    yield
    assert raised == []


def _key(tool: str, arguments: Mapping[str, Any]) -> str:
    return tool + json.dumps(arguments, sort_keys=True)


def _described(
    component_id: str,
    stored_intent: Mapping[str, Any],
    *,
    fact_summary: Mapping[str, Any] | None = None,
) -> ToolResult:
    """presentation-mcp's recorded `describe_component` result, naming `component_id`
    and holding `stored_intent`, and `fact_summary` in place of the recorded one when
    given."""
    meta = _DESCRIBED["_meta"]
    body = {
        **meta[COMPONENT_REPLY_META_KEY],
        "component_id": component_id,
        "stored_intent": stored_intent,
    }
    if fact_summary is not None:
        body["fact_summary"] = fact_summary
    return ToolResult(
        content=[TextContent(type="text", text=block["text"]) for block in _DESCRIBED["content"]],
        meta={
            COMPONENT_REPLY_META_KEY: body,
            COMPONENT_META_KEY: {**meta[COMPONENT_META_KEY], "component_id": component_id},
        },
    )


# The resolved revision a stored card's write reply carries, which the chart requires.
_RESOLVED = {RESOLVED_PAYLOAD_META_KEY: {"component": {"type": "line_chart"}}}


def _written(component_id: str, token: str) -> ToolResult:
    """A create's reply in `write_component`'s shape: the projection, and the payload
    with its token in `_meta`."""
    return ToolResult(
        content=[TextContent(type="text", text=f"Bar chart (`{component_id}`, revision 1).")],
        meta={
            **_RESOLVED,
            COMPONENT_REPLY_META_KEY: {"component_id": component_id, "write_token": token},
            COMPONENT_META_KEY: {"component_id": component_id, "revision": 1},
        },
    )


_KIND = "financingProvider_party_kind"


def _donor_frame(values: Mapping[str, Mapping[str, float]], *, unit: str = "USDollar") -> Frame:
    """A frame of `ODA` from each donor `values` names, by period, each donor a party,
    every row in `unit`."""
    return Frame.build(
        role_keys=["financingProvider", _KIND],
        rows=[
            {
                "stat_var": ODA,
                "financingProvider": donor,
                _KIND: "party",
                "time_period": period,
                "value": value,
                "unit": unit,
            }
            for donor, by_period in values.items()
            for period, value in by_period.items()
        ],
    )


def _growing(donors: Sequence[str], periods: Sequence[str]) -> dict[str, dict[str, float]]:
    """Each donor's value at every period its place in `donors` plus one, so the last
    donors are the largest."""
    return {donor: dict.fromkeys(periods, float(n + 1)) for n, donor in enumerate(donors)}


class Hold(Protocol):
    async def __call__(
        self,
        ref: Mapping[str, str],
        values: Mapping[str, Mapping[str, float]],
        *,
        unit: str = "USDollar",
    ) -> None: ...


@pytest.fixture
async def held() -> AsyncIterator[Hold]:
    """Holds a frame of donors' values under a pair as `get_data` holds a fetched frame,
    in the store the chart reads its rows from."""
    store = InMemoryMaterialisationStore()

    async def hold(
        ref: Mapping[str, str],
        values: Mapping[str, Mapping[str, float]],
        *,
        unit: str = "USDollar",
    ) -> None:
        trace = MaterialisationTrace(
            upstream_trace={"graph_revision": "rev_test", "facets": []}, **ref
        )
        await hold_root(store, FrameRef(**ref), frame=_donor_frame(values, unit=unit), trace=trace)

    set_store(store)
    try:
        yield hold
    finally:
        set_store(None)


def _years(start: int, end: int) -> list[str]:
    return [str(year) for year in range(start, end + 1)]


def _write_of(executor: Any) -> dict[str, Any]:
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    return write


class _Replay:
    """An executor answering each call from the recorded replies, and from `extra`.

    Each recording holds a child's reply as the harness reads it in process: its text,
    its `structuredContent` (a frame view, or a verb's `{spec_id, content_version}`) and
    the declared `_meta` keys it writes, without the moves `_meta`. A verb's success
    carries its pair again in its moves `_meta`, as the child in process writes it.
    """

    def __init__(self, extra: Mapping[str, ToolResult] | None = None) -> None:
        self.replies: dict[str, ToolResult] = dict(extra or {})
        for reply in _REPLIES:
            meta, structured = reply["meta"], reply["structured"]
            if not reply["is_error"] and reply["tool"] not in ("describe_frame", "write_component"):
                frame = {key: structured[key] for key in ("spec_id", "content_version")}
                meta = {**(meta or {}), MOVES_META_KEY: {"frame_ref": frame, "moves": []}}
            if reply["tool"] == "write_component" and not reply["is_error"]:
                meta = {**(meta or {}), **_RESOLVED}
            self.replies.setdefault(
                _key(reply["tool"], reply["arguments"]),
                ToolResult(
                    content=[TextContent(type="text", text=b["text"]) for b in reply["content"]],
                    structured_content=structured,
                    meta=meta,
                    is_error=reply["is_error"],
                ),
            )
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        reply = self.replies.get(_key(tool, arguments))
        if reply is None:
            raise AssertionError(f"no recorded reply to {tool} {json.dumps(arguments)}")
        return op_result(tool, reply)

    def sent(self, tool: str) -> list[dict[str, Any]]:
        return [arguments for name, arguments in self.calls if name == tool]


# ----------------------------------------------------------------------------
# Creating


@pytest.mark.parametrize(
    "recipe",
    [
        pytest.param({"recipe": "ranked_bar"}, id="named"),
        # A frame of one period and several series draws as a ranking with no recipe.
        pytest.param({}, id="by-default"),
    ],
)
async def test_a_ranked_bar_draws_every_member_of_a_ranked_result(
    monkeypatch: pytest.MonkeyPatch, recipe: dict[str, str]
) -> None:
    async def manifest(ref: FrameRef) -> dict[str, Any]:
        assert ref == FrameRef(**TOP_FIVE)
        op_spec = {"verb": "rank", "parameters": {"rank_by": ["financingProvider"], "limit": 5}}
        inputs = {"frame_ref": {"frame": KEN_ALL, "root": 0}}
        return {"recipe": {"tree": {"frame": TOP_FIVE, "op_spec": op_spec, "inputs": inputs}}}

    monkeypatch.setattr(derived_frames, "read_derived_manifest", manifest)
    replay = _Replay()

    result = await run_chart(
        {"frame_ref": TOP_FIVE, "title": "Top five donors to Ethiopia"} | recipe, replay
    )

    assert result.ok, result.text
    [write] = replay.sent("write_component")
    assert write["intent"]["type"] == "bar_chart"
    assert write["intent"]["order"] == {"by": "value", "direction": "descending"}
    assert sorted(write["intent"]["select"]["financingProvider"]) == [
        "EuropeanUnionInstitutions",
        "GlobalFund",
        "InternationalDevelopmentAssociation",
        "country/DEU",
        "country/USA",
    ]
    assert result.expansion == ("write_component",)


async def test_a_trend_of_one_series_selects_its_stat_var_and_names_its_handles() -> None:
    replay = _Replay()

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "title": "Germany's ODA to Kenya"}, replay
    )

    assert result.ok, result.text
    assert replay.sent("write_component") == [{"intent": DEU_TREND}]
    assert result.text.splitlines()[0] == (
        "Line chart made (component_id=`cmp_01M8EA9K7RHSEMB9KP4AMG1RE1`, revision 1, "
        "write_token=cmw_Su0XPAJuAnbLHSi2OA4haA). Pass both to chart to change it, and keep "
        f"the token out of replies. {NO_SHOW_CLAUSE} {VALUES_FROM_DESCRIBE_CLAUSE}"
    )
    assert result.frame_ref is None


class _CountedSnapshot:
    """dfo-apis' snapshot route, counting each path read; it answers nothing."""

    def __init__(self) -> None:
        self.paths: list[str] = []

    async def request(self, method: str, path: str, **_: Any) -> Any:
        self.paths.append(path)
        raise AssertionError(f"read {path}")

    async def aclose(self) -> None:
        pass


async def test_a_line_chart_reads_its_frames_verdict_and_no_move_facts() -> None:
    """A trend under its cap reads the frame's mint record for its verdict and no snapshot
    manifest."""
    store = InMemoryMaterialisationStore()
    await store.put_mint_record(
        MintRecord(
            frame=FrameRef(**DEU),
            dataset=FrameRef(**DEU),
            options=dict(DEFAULT_MINT_OPTIONS),
            artifact_digest="sha256:" + "d" * 64,
        )
    )
    snapshot = _CountedSnapshot()
    set_store(store)
    client_holder.set_client(snapshot)  # ty: ignore[invalid-argument-type]
    try:
        result = await run_chart(DEU_TREND_ARGS, _Replay())
    finally:
        client_holder.set_client(None)
        set_store(None)

    assert result.ok, result.text
    assert snapshot.paths == []


async def test_a_trend_over_its_cap_draws_the_largest_at_the_period_most_hold(
    held: Hold,
) -> None:
    """Thirty donors over 2015-2022 draw as the 8 largest at 2022, the period most of them
    hold, read from the frame's rows with no call to dfo-apis but the write, and the
    answer says so."""
    await held(DEU, _growing(_MEMBERS, _years(2015, 2022)))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS, coverage=["2015", "2022"])], write_component=[_WROTE]
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider"}, executor
    )

    assert result.ok, result.text
    assert executor.tools() == ["describe_frame", "write_component"]
    assert sorted(_write_of(executor)["intent"]["select"]["financingProvider"]) == _MEMBERS[22:]
    assert "It shows the 8 largest of the 30 providers with a value in 2022." in result.text
    assert result.expansion == ("write_component",)


async def test_a_ranked_bar_draws_the_period_its_members_were_ranked_at(held: Hold) -> None:
    """With more donors than a ranked bar draws, the cut that picks them and the bars
    drawn name one period: 2022, the latest every donor holds, though three donors
    reporting 2023 lead it."""
    cap = CAPS["ranked_bar"]
    donors = _MEMBERS[: cap + 1]
    values = _growing(donors, _years(2020, 2022))
    for donor in donors[:3]:
        values[donor]["2023"] = 1000.0
    await held(DEU, values)
    executor = _Answers(
        describe_frame=[_view(donors, coverage=["2020", "2023"])], write_component=[_WROTE]
    )

    result = await run_chart({"frame_ref": DEU, "recipe": "ranked_bar"}, executor)

    assert result.ok, result.text
    intent = _write_of(executor)["intent"]
    assert intent["window"] == {"start": "2022", "end": "2022"}
    assert sorted(intent["select"]["financingProvider"]) == donors[1:]
    assert f"It shows the {cap} largest of the {cap + 1} providers with a value in 2022." in (
        result.text
    )


@pytest.mark.parametrize(
    ("recipe", "window", "refused", "pinned"),
    [
        pytest.param("ranked_bar", {"end": LATEST}, True, None, id="ranked-bar-to-the-latest"),
        pytest.param(
            "trend", {"start": {**LATEST, "offset": -3}, "end": LATEST}, True, None, id="trend"
        ),
        pytest.param("trend", {"start": "2019", "end": "2022"}, False, None, id="trend-fixed"),
        pytest.param("ranked_bar", None, False, "2022", id="ranked-bar-pinned"),
    ],
)
async def test_a_chart_counting_its_periods_from_the_latest_data_is_not_cut_to_a_pick(
    held: Hold,
    recipe: str,
    window: dict[str, Any] | None,
    refused: bool,
    pinned: str | None,
) -> None:
    """As Studio's `latest_periods` does (`harness.cards.charts.intent._moves`): a chart over the
    cap whose caller states a window counted from the latest data, on a frame that does not
    roll, is refused `show_over_cap` before any write, since a list of the largest values
    picked today would not follow it. Periods stated as years leave it cut, and a ranked bar with
    no window is placed at the latest period every donor it draws holds, 2022, as Studio
    pins its cut (`harness.cards.charts.intent.decide`)."""
    # More donors than any chart's 24 series, so dfo-apis certainly refuses them uncut.
    donors = _MEMBERS[:25]
    values = _growing(donors, _years(2019, 2022))
    for donor in donors[:2]:
        values[donor]["2023"] = 1.0
    await held(DEU, values)
    executor = _Answers(
        describe_frame=[_view(donors, coverage=["2019", "2023"])], write_component=[_WROTE]
    )
    arguments: dict[str, Any] = {
        "frame_ref": DEU,
        "recipe": recipe,
        "compare": "financingProvider",
    }
    if window is not None:
        arguments["window"] = window

    result = await run_chart(arguments, executor)

    if refused:
        assert result.refusal is not None
        assert result.refusal["code"] == "show_over_cap"
        assert executor.tools() == ["describe_frame"]
    else:
        assert result.ok, result.text
        intent = _write_of(executor)["intent"]
        assert len(intent["select"]["financingProvider"]) == CAPS[recipe]
        if pinned is not None:
            assert intent["window"] == {"start": pinned, "end": pinned}


@pytest.mark.parametrize(
    ("periods", "window", "moves", "change"),
    [
        pytest.param(_years(2021, 2023), None, False, True, id="year-pinned"),
        pytest.param(
            _years(2021, 2023),
            {"start": {"anchor": "latest", "offset": -1}, "end": {"anchor": "latest"}},
            True,
            True,
            id="caller-relative",
        ),
        # A frame's rows hold years, months and days, so a month stands for a quarter here.
        pytest.param(["2021-11", "2021-12", "2022-01"], None, False, True, id="month-at-january"),
        pytest.param(["2022-01", "2022-02", "2022-03"], None, False, True, id="month-at-march"),
        pytest.param(["2015/2022"], None, False, False, id="one-span"),
    ],
)
async def test_a_headline_is_judged_moving_by_the_periods_its_intent_states(
    held: Hold, periods: list[str], window: Any, moves: bool, change: bool
) -> None:
    """The periods a headline states are its `window` and `change.basis`, and
    `holds_relative_period` judges those, the rule Studio's cards are held to. A headline
    with no window is pinned at the period its rows draw and holds a percent change from
    the period before, in a year's first month as in a later one; a one-span frame
    states no period; a caller's relative window moves."""
    await held(DEU, _growing(_MEMBERS[:3], periods))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:3], coverage=[periods[0], periods[-1]])],
        write_component=[_WROTE],
    )
    arguments: dict[str, Any] = {
        "frame_ref": DEU,
        "recipe": "headline",
        "compare": "financingProvider",
        "show": [_MEMBERS[1]],
    }
    if window is not None:
        arguments["window"] = window

    result = await run_chart(arguments, executor)

    assert result.ok, result.text
    intent = _write_of(executor)["intent"]
    assert holds_relative_period(intent) is moves
    assert ("change" in intent) is change


@pytest.mark.parametrize(
    "window",
    [None, {"start": {**LATEST, "offset": -1}, "end": LATEST}],
    ids=["no-window", "relative-window"],
)
async def test_a_headline_naming_no_one_value_of_its_compare_is_refused_before_any_write(
    window: dict[str, Any] | None,
) -> None:
    """A headline draws one series, as Studio's stat card does, so a compare of thirty
    donors with no `show` is refused `headline_needs_one_series` after the frame's read
    alone, whatever its window."""
    coverage = ["2015/2022", "2015/2022"]
    executor = _Answers(describe_frame=[_view(_MEMBERS[:30], coverage=coverage)])
    arguments: dict[str, Any] = {
        "frame_ref": DEU,
        "recipe": "headline",
        "compare": "financingProvider",
    }
    if window is not None:
        arguments["window"] = window

    result = await run_chart(arguments, executor)

    assert result.code == "headline_needs_one_series"
    assert executor.tools() == ["describe_frame"]


@pytest.mark.parametrize("rolling", [None, RollingCards(replay=None)], ids=["plain", "rolling"])
async def test_a_write_reply_with_no_resolved_revision_hands_back_the_stored_card(
    rolling: RollingCards | None, caplog: pytest.LogCaptureFixture
) -> None:
    """The platform stored a card but returned nothing resolved to draw it from, so the
    chart refuses `resolved_revision_unavailable`, as `McpExecutor._write` does, whichever
    path sent the write. The stored component's handle is in `fix`, so the caller revises
    it; no second create follows. The write token is in no log line."""
    token = "cmw_TheTokenTheRendererGot1"
    bare = ToolResult(
        content=[
            TextContent(type="text", text="Table (`cmp_01M8EA9K7RHSEMB9KP4AMG1RE1`, revision 1).")
        ],
        meta={
            COMPONENT_REPLY_META_KEY: {
                "component_id": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1",
                "write_token": token,
            }
        },
    )
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2023"])], write_component=[bare]
    )

    with caplog.at_level(logging.DEBUG):
        result = await run_chart(
            {"frame_ref": DEU, "recipe": "trend", "window": {"start": "2019", "end": "2022"}},
            executor,
            rolling=rolling,
        )

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.RESOLVED_REVISION_UNAVAILABLE
    assert result.refusal["fix"] == {
        "component_id": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1",
        "write_token": token,
    }
    assert executor.tools() == ["describe_frame", "write_component"]
    assert token not in caplog.text


async def test_a_revise_reply_with_no_resolved_revision_hands_back_the_call_s_own_handle() -> None:
    """A reply that names no component leaves the handle the revise was called with in
    `fix`; a create whose reply names none either has no handle to give, and says nothing
    about repeating or revising."""
    component = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
    bare = ToolResult(content=[TextContent(type="text", text="Table.")])
    executor = _Answers(
        describe_component=[_described(component, DEU_TREND)], write_component=[bare]
    )

    revised = await run_chart(
        {"component_id": component, "write_token": "cmw_x" * 3, "title": "A new title"}, executor
    )

    assert revised.refusal is not None
    assert revised.refusal["code"] == HarnessCode.RESOLVED_REVISION_UNAVAILABLE
    assert revised.refusal["fix"] == {"component_id": component, "write_token": "cmw_x" * 3}

    created = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "window": {"start": "2019", "end": "2022"}},
        _Answers(
            describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2023"])],
            write_component=[bare],
        ),
    )

    assert created.refusal is not None
    assert created.refusal["code"] == HarnessCode.RESOLVED_REVISION_UNAVAILABLE
    assert created.refusal["fix"] == {}


async def test_a_headline_with_no_period_before_it_in_the_frame_is_drawn_alone(
    held: Hold,
) -> None:
    """A headline on a frame of one period has none to step back to, so it draws that
    period alone, as Studio's stat card does: no window and no change, and its answer
    says nothing of a change, which only a value that is not positive explains."""
    await held(DEU, _growing(_MEMBERS[:2], ["2023"]))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:2], coverage=["2023", "2023"])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {
            "frame_ref": DEU,
            "recipe": "headline",
            "compare": "financingProvider",
            "show": [_MEMBERS[1]],
        },
        executor,
    )

    assert result.ok, result.text
    intent = _write_of(executor)["intent"]
    assert ("window" in intent, "change" in intent) == (False, False)
    assert "with no change" not in result.text


_SPAN = "2015/2022"


@pytest.mark.parametrize(
    ("arguments", "argument"),
    [
        pytest.param({"recipe": "trend"}, "recipe", id="trend"),
        pytest.param(
            {"recipe": "ranked_bar", "window": {"start": "2021", "end": "2022"}},
            "window",
            id="window-inside-the-span",
        ),
    ],
)
async def test_a_chart_a_frame_of_one_span_cannot_draw_is_refused_before_the_write(
    arguments: dict[str, Any], argument: str
) -> None:
    """Every row of the frame covers 2015/2022, its one period. A trend has no run of
    periods to draw, and a window holding part of the span none of it, so each is
    refused `frame_holds_one_span` naming the argument to change, before any write."""
    executor = _Answers(describe_frame=[_view(_MEMBERS[:3], coverage=[_SPAN, _SPAN])])

    result = await run_chart(
        {"frame_ref": DEU, "compare": "financingProvider", **arguments}, executor
    )

    assert result.code == HarnessCode.FRAME_HOLDS_ONE_SPAN
    assert (result.refusal or {})["fix"]["argument"] == argument
    assert executor.tools() == ["describe_frame"]


async def test_a_window_a_frame_of_one_span_holds_whole_is_left_out_and_said(
    held: Hold,
) -> None:
    """A ranked bar of the latest four periods of a frame whose rows all cover 2015/2022
    draws that span: the window is left out, and the answer says so and names the span."""
    await held(DEU, _growing(_MEMBERS[:3], [_SPAN]))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:3], coverage=[_SPAN, _SPAN])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {
            "frame_ref": DEU,
            "recipe": "ranked_bar",
            "compare": "financingProvider",
            "window": {"start": {**LATEST, "offset": -3}, "end": LATEST},
        },
        executor,
    )

    assert result.ok, result.text
    assert "window" not in _write_of(executor)["intent"]
    assert "The data holds the one period 2015 to 2022, so the window was left out." in (
        result.text
    )


@pytest.mark.parametrize(
    ("arguments", "stored_extra"),
    [
        pytest.param(
            {"recipe": "ranked_bar"},
            {"window": {"start": "2015", "end": "2022"}},
            id="stored-window-covering-the-span",
        ),
        pytest.param(
            {"recipe": "table"},
            {"order": {"by": "value", "direction": "descending", "period": _SPAN}},
            id="stored-order-at-the-span",
        ),
    ],
)
async def test_a_revise_of_a_card_stored_beside_its_span_changes_nothing_it_did_not_send(
    held: Hold, arguments: dict[str, Any], stored_extra: dict[str, Any]
) -> None:
    """A card stored on a frame of the one period 2015/2022 with a window covering it, or
    an order ranked at it, which dfo-apis accepts, is written by `/mcp` with neither. A
    revise sending only its members restated is no change, and says nothing of a window
    the call did not send."""
    await held(DEU, _growing(_MEMBERS[:3], [_SPAN]))
    view = _view(_MEMBERS[:3], coverage=[_SPAN, _SPAN])
    stored = {
        **await _created(view, {**arguments, "compare": "financingProvider"}),
        **stored_extra,
    }
    executor = _Answers(
        describe_component=[_described("cmp_1", stored), _stored_chart("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "show": _MEMBERS[:3]}, executor
    )

    assert result.ok, result.text
    assert "write_component" not in executor.tools()
    assert "unchanged" in result.text.splitlines()[0]
    assert "The call matches the stored chart, so nothing was written." in result.text


async def test_a_revise_that_drops_a_stored_window_does_not_say_the_call_sent_it(
    held: Hold,
) -> None:
    """The window a stored card holds over its frame's one span is written as none when
    the revise changes something else, and the answer does not say a window was left
    out, which the call never sent."""
    await held(DEU, _growing(_MEMBERS[:3], [_SPAN]))
    view = _view(_MEMBERS[:3], coverage=[_SPAN, _SPAN])
    stored = {
        **await _created(view, {"recipe": "ranked_bar", "compare": "financingProvider"}),
        "window": {"start": "2015", "end": "2022"},
    }
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "show": _MEMBERS[:2]}, executor
    )

    assert result.ok, result.text
    assert _write_of(executor)["intent"]["window"] is None
    assert "left out" not in result.text


@pytest.mark.parametrize(
    "window",
    [
        pytest.param({"start": _SPAN, "end": _SPAN}, id="names-the-span"),
        pytest.param({"start": LATEST, "end": LATEST}, id="the-latest-period"),
    ],
)
async def test_a_window_naming_the_span_or_its_latest_period_is_not_called_left_out(
    held: Hold, window: dict[str, Any]
) -> None:
    """A window naming the one period a frame holds, or its latest period, asks for what
    is drawn: the answer does not say the window was left out."""
    await held(DEU, _growing(_MEMBERS[:3], [_SPAN]))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:3], coverage=[_SPAN, _SPAN])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {
            "frame_ref": DEU,
            "recipe": "ranked_bar",
            "compare": "financingProvider",
            "window": window,
        },
        executor,
    )

    assert result.ok, result.text
    assert "window" not in _write_of(executor)["intent"]
    assert "left out" not in result.text


async def test_a_headline_on_a_daily_frame_states_no_period_and_no_change(held: Hold) -> None:
    """`previous_period` steps back a year, quarter or month only, and a daily coverage
    counts no periods, so a headline on a daily frame is written as Studio writes its stat
    card there: no window, so it is not judged to move, and no change asked of one
    period."""
    daily = ["2023-06-29", "2023-06-30"]
    await held(DEU, _growing(_MEMBERS[:2], daily))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:2], coverage=daily)], write_component=[_WROTE]
    )

    result = await run_chart(
        {
            "frame_ref": DEU,
            "recipe": "headline",
            "compare": "financingProvider",
            "show": [_MEMBERS[1]],
        },
        executor,
    )

    assert result.ok, result.text
    intent = _write_of(executor)["intent"]
    assert ("window" in intent, "change" in intent) == (False, False)
    assert holds_relative_period(intent) is False


@pytest.mark.parametrize(
    "later",
    [pytest.param(["2023"], id="one-year-on"), pytest.param(["2023", "2024"], id="two-years-on")],
)
async def test_a_ranked_bar_under_its_cap_draws_every_value_at_the_compared_period(
    held: Hold, later: list[str]
) -> None:
    """Four donors fit a ranked bar, so it draws all four, cut by none, at 2022, the
    latest period all four hold, though one holds the years after."""
    values = _growing(_MEMBERS[:4], _years(2015, 2022))
    values[_MEMBERS[0]] |= dict.fromkeys(later, 1.0)
    await held(DEU, values)
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", later[-1]])],
        write_component=[_WROTE],
    )

    result = await run_chart({"frame_ref": DEU, "recipe": "ranked_bar"}, executor)

    assert result.ok, result.refusal
    assert executor.tools() == ["describe_frame", "write_component"]
    intent = _write_of(executor)["intent"]
    assert intent["select"] == {"financingProvider": _MEMBERS[:4]}
    assert intent["window"] == {"start": "2022", "end": "2022"}
    assert result.expansion == ("write_component",)


@pytest.mark.parametrize(
    ("recipe", "coverage", "limit"),
    [
        pytest.param("table", (1900, 2023), 16, id="table-of-124-periods"),
        pytest.param("table", (2015, 2023), 24, id="table-of-9-periods"),
        pytest.param("trend", (1900, 2023), 8, id="trend"),
    ],
)
async def test_a_table_draws_no_more_series_than_its_rows_hold_over_the_frames_periods(
    held: Hold, recipe: str, coverage: tuple[int, int], limit: int
) -> None:
    """A table draws at most 2000 rows, so over 124 periods it draws 16 of 30 donors;
    over 9 periods, the 24 any chart draws."""
    await held(DEU, _growing(_MEMBERS, _years(*coverage)))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS, coverage=[str(year) for year in coverage])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": recipe, "compare": "financingProvider"}, executor
    )

    assert result.ok, result.text
    assert len(_write_of(executor)["intent"]["select"]["financingProvider"]) == limit
    assert f"It shows the {limit} largest of the 30 providers" in result.text


async def test_a_new_chart_without_a_whole_frame_pair_is_refused_before_any_call() -> None:
    replay = _Replay()

    result = await run_chart({"frame_ref": DEU["spec_id"], "recipe": "trend"}, replay)

    assert result.code == "frame_invalid"
    assert replay.calls == []


# ----------------------------------------------------------------------------
# What a chart draws

_MEMBERS = [f"country/C{n:02d}" for n in range(30)]


def _serve_derived(
    monkeypatch: pytest.MonkeyPatch,
    dimension: str,
    members: list[str],
    stat_var: str,
    *,
    kinds: bool = False,
    ranking: PlanRanking | None = None,
) -> None:
    """Serve every derived frame's file as dfo-apis' analysis runner would, holding
    each of `members` of `dimension` from 2015 to 2022, its value its place in
    `members`, so the chart's rows are counted. With `kinds` each
    row holds its member's kind, and the frame's plan holds the one `ranking`."""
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
    served = DerivedFile(
        data=buffer.getvalue(), num_rows=len(rows), rank_positions=False, ranking=ranking
    )

    async def derived(_: FrameRef) -> DerivedFile:
        return served

    async def held_ranking(_: FrameRef) -> PlanRanking | None:
        return ranking

    monkeypatch.setattr(frame_rows, "derived_file", derived)
    monkeypatch.setattr(frame_rows, "derived_ranking", held_ranking)


def _view(
    values: list[str],
    *,
    coverage: list[str] | None,
    truncated: bool = False,
    plural: bool = False,
    unit: str | None = None,
) -> ToolResult:
    """`describe_frame`'s view of a frame of one StatVar over `values` donors, the
    donors marked `plural` when asked, listing the frame's one `unit` when given."""
    view = {
        "dimensions": [
            {
                "name": "financingProvider",
                "values": values,
                "total_count": len(values) + (10 if truncated else 0),
                "truncated": truncated,
                **({"plural": True} if plural else {}),
            },
            {"name": "stat_var", "values": [ODA], "total_count": 1},
            *([{"name": "unit", "values": [unit], "total_count": 1}] if unit else []),
        ],
        "coverage": coverage,
        "series_count": len(values),
    }
    return ToolResult(
        content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
    )


def _dimension_view(values: list[str], *, truncated: bool = False) -> ToolResult:
    """`describe_frame`'s view of the one dimension a call names, listing `values`,
    in part when `truncated`."""
    view = {
        "dimension": "financingProvider",
        "values": values,
        "total_count": len(values) + (10 if truncated else 0),
        "truncated": truncated,
    }
    return ToolResult(
        content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
    )


class _Answers:
    """An executor answering each call to a tool with the next of its `answers`,
    recording each call."""

    def __init__(self, **answers: list[ToolResult]) -> None:
        self.answers = answers
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        return op_result(tool, self.answers[tool].pop(0))

    def tools(self) -> list[str]:
        return [tool for tool, _ in self.calls]


_WROTE = ToolResult(
    content=[TextContent(type="text", text="Table (`cmp_1`, revision 1).")], meta=_RESOLVED
)


@pytest.mark.parametrize(("coverage", "periods"), COVERAGES)
async def test_a_table_over_any_coverage_cuts_to_the_most_it_draws(
    held: Hold, coverage: list[str] | None, periods: int | None
) -> None:
    """A table's limit is an integer however the frame states its periods, so a
    coverage of quarters or of mixed grains cuts and draws rather than failing."""
    await held(DEU, _growing(_MEMBERS, ["2020"]))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS, coverage=coverage)], write_component=[_WROTE]
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "table", "compare": "financingProvider"}, executor
    )

    assert result.ok, result.refusal
    drawn = _write_of(executor)["intent"]["select"]["financingProvider"]
    periods = window_periods(None, {"coverage": coverage})
    assert len(drawn) == chart_draws(type_="table", periods=periods, limits=LIMITS)


@pytest.mark.parametrize(
    ("show", "truncated", "code"),
    [
        pytest.param(_MEMBERS[:9], False, "show_over_cap", id="over-the-cap"),
        pytest.param(["country/ZZZ"], False, "show_not_in_frame", id="outside-the-frame"),
        pytest.param(["country/ZZZ"], True, None, id="outside-a-truncated-listing"),
        pytest.param([], False, "show_empty", id="empty-list"),
    ],
)
async def test_a_chart_refuses_a_show_it_cannot_draw_before_writing(
    show: list[str], truncated: bool, code: str | None
) -> None:
    """A trend draws at most its cap of values, each a value of the compare dimension
    the frame holds; a dimension no read lists whole cannot be checked, so the write
    judges it."""
    executor = _Answers(
        describe_frame=[
            _view(_MEMBERS[:20], coverage=["2015", "2020"], truncated=truncated),
            _dimension_view(_MEMBERS[:20], truncated=True),
        ],
        write_component=[_WROTE],
    )

    result = await run_chart({"frame_ref": DEU, "recipe": "trend", "show": show}, executor)

    assert result.code == code
    assert ("write_component" in executor.tools()) is (code is None)
    if code == "show_over_cap":
        assert (result.refusal or {})["fix"] == {"argument": "show", "cap": 8}
    if code == "show_not_in_frame":
        assert (result.refusal or {})["fix"] == {"argument": "show"}
        message = (result.refusal or {})["message"]
        assert "describe the frame for them" in message
        assert not any(member in message for member in _MEMBERS)
    if code == "show_empty":
        assert (result.refusal or {})["fix"] == {"argument": "show"}


_CMP = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
_CMW = "cmw_Su0XPAJuAnbLHSi2OA4haA"


def _frame_described(view: dict[str, Any]) -> ToolResult:
    """`describe_frame` answering `view`."""
    return ToolResult(content=[TextContent(type="text", text="frame")], structured_content=view)


# Two dimensions each holding several values, neither naming the series by itself.
_TWO_PLURAL = {
    "dimensions": [
        {"name": "financingProvider", "values": ["country/FRA", "country/DEU"], "total_count": 2},
        {"name": "recipient", "values": ["country/KEN", "country/ETH"], "total_count": 2},
        {"name": "stat_var", "values": [ODA], "total_count": 1},
    ],
    "coverage": ["2015", "2020"],
    "series_count": 4,
}


@pytest.mark.parametrize(
    ("arguments", "answers", "code"),
    [
        pytest.param(
            {"component_id": "not-a-component"}, {}, "component_invalid", id="component-id"
        ),
        pytest.param(
            {"component_id": _CMP, "write_token": "not-a-token"},
            {},
            "write_token_invalid",
            id="write-token",
        ),
        pytest.param(
            {"component_id": _CMP, "write_token": _CMW},
            {"describe_component": [_frame_described({})]},
            "component_not_a_chart",
            id="not-a-chart",
        ),
        pytest.param(
            {"frame_ref": DEU, "recipe": "trend"},
            {"describe_frame": [_view([], coverage=["2015", "2020"])]},
            "frame_empty",
            id="empty-frame",
        ),
        pytest.param(
            {"frame_ref": DEU, "recipe": "trend"},
            {"describe_frame": [_frame_described({"dimensions": "unreadable"})]},
            "frame_unreadable",
            id="unreadable-frame",
        ),
        pytest.param(
            {"frame_ref": DEU, "recipe": "trend", "compare": "flavour"},
            {"describe_frame": [_view(_MEMBERS[:4], coverage=["2015", "2020"])]},
            "role_unresolved",
            id="unknown-compare",
        ),
        pytest.param(
            {"frame_ref": DEU, "recipe": "trend", "show": "the largest"},
            {"describe_frame": [_view(_MEMBERS[:4], coverage=["2015", "2020"])]},
            "show_invalid",
            id="show-of-neither-shape",
        ),
        pytest.param(
            {"frame_ref": DEU, "recipe": "trend"},
            {"describe_frame": [_frame_described(_TWO_PLURAL)]},
            "chart_compare_ambiguous",
            id="two-plural-dimensions",
        ),
    ],
)
async def test_a_chart_refuses_a_call_it_cannot_draw_before_writing(
    arguments: dict[str, Any], answers: dict[str, list[ToolResult]], code: str
) -> None:
    """Each of the chart's own refusals of a call it cannot draw, before any write; the
    autouse fixture checks each message states every value its `fix` holds."""
    executor = _Answers(**answers, write_component=[_WROTE])

    result = await run_chart(arguments, executor)

    assert result.code == code
    assert "write_component" not in executor.tools()


async def test_a_show_frame_without_the_compare_column_names_the_columns_it_has() -> None:
    """A ranked frame passed as `show` that holds no column of compare is refused, and
    the message names the columns it does hold, the values of `fix.columns`."""
    ranked = {"dimensions": [{"name": "stat_var", "values": [ODA], "total_count": 1}]}
    executor = _Answers(
        describe_frame=[
            _view(_MEMBERS[:4], coverage=["2015", "2020"]),
            ToolResult(content=[], structured_content=ranked),
        ],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider", "show": GBR},
        executor,
    )

    assert result.code == "show_frame_lacks_compare"
    assert (result.refusal or {})["fix"] == {"columns": ["stat_var"]}
    assert "write_component" not in executor.tools()


@pytest.mark.parametrize("held", [pytest.param(8, id="whole"), pytest.param(9, id="counted")])
@pytest.mark.parametrize("missing", [pytest.param(1, id="one"), pytest.param(5, id="five")])
async def test_a_show_outside_the_frame_names_its_values_only_as_a_whole_list(
    held: int, missing: int
) -> None:
    """A frame of at most `LISTED_MOST` values names each in `fix` and the message; a
    larger one names none and states their count. Up to 3 missing values are named;
    more are counted, and none is said to be in the frame."""
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:held], coverage=["2015", "2020"])],
        write_component=[_WROTE],
    )
    absent = [f"country/Z{n:02d}" for n in range(missing)]

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider", "show": absent},
        executor,
    )

    refusal = result.refusal or {}
    message = refusal["message"]
    assert result.code == "show_not_in_frame"
    whole = held <= LISTED_MOST
    assert refusal["fix"].get("values") == (_MEMBERS[:held] if whole else None)
    assert all(member in message for member in _MEMBERS[:held]) is whole
    assert (f"It holds {held} providers;" in message) is not whole
    assert all(value in message for value in absent) is (missing == 1)
    assert (f"{missing} of the providers show names are not in the frame." in message) is (
        missing > 3
    )


async def test_a_show_that_repeats_a_value_draws_it_once() -> None:
    """A table's select lists at most 30 values in the platform's schema, and the cap
    counts distinct values, so a value `show` repeats 31 times is written once."""
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:20], coverage=["2015", "2020"])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "table", "show": [_MEMBERS[1]] * 31 + [_MEMBERS[0]]},
        executor,
    )

    assert result.ok, result.refusal
    select = _write_of(executor)["intent"]["select"]
    assert select["financingProvider"] == [_MEMBERS[1], _MEMBERS[0]]


def _labelled(labels: Mapping[str, str] | None) -> ReadLabels:
    """A label read answering `labels` for the cells it holds, `None` as a failed read."""

    async def read(cells: Sequence[tuple[str, str]], column: str) -> Mapping[str, str] | None:
        del column
        if labels is None:
            return None
        return {value: labels[value] for _, value in cells if value in labels}

    return read


@pytest.mark.parametrize(
    ("labels", "code", "fix"),
    [
        pytest.param(
            {_MEMBERS[3]: "Kenya", _MEMBERS[4]: "Kenya"},
            "entity_label_ambiguous",
            {"column": "financingProvider", "values": _MEMBERS[3:5]},
            id="two-values",
        ),
        pytest.param(
            None,
            "service_unavailable",
            {"column": "financingProvider", "value": "Kenya"},
            id="read-failed",
        ),
    ],
)
async def test_a_show_label_two_values_hold_or_no_read_could_match_refuses_before_writing(
    labels: Mapping[str, str] | None, code: str, fix: dict[str, Any]
) -> None:
    """A `show` value read as a label is matched as a `run_steps` step matches one: a
    label two values hold refuses naming both, and a label read that failed refuses to
    retry after a wait, since the label may be among those unread."""
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:20], coverage=["2015", "2020"])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "table", "compare": "financingProvider", "show": ["Kenya"]},
        executor,
        read_labels=_labelled(labels),
    )

    refusal = result.refusal or {}
    assert (result.code, refusal["fix"]) == (code, fix)
    assert "write_component" not in executor.tools()
    assert '"Kenya"' in refusal["message"]


async def test_a_label_a_digest_prints_for_a_frame_of_many_countries_is_drawn_and_filtered() -> (
    None
):
    """An analysis digest prints a country by its label alone (`key_text`), so `chart`'s
    `show` and a `filter` step that follow both name it by that label. Over a frame of
    more countries than one label read of a digest covers, both resolve it to the
    frame's value, through the graph's node read in batches."""
    countries = {f"country/C{number:03d}": f"Country {number}" for number in range(240)}
    values = list(countries)
    picked = values[-1]
    batches: list[list[str]] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        dcids = json.loads(request.content)["dcids"]
        batches.append(dcids)
        nodes = [{"ref": dcid, "kind": "country", "label": countries[dcid]} for dcid in dcids]
        return httpx2.Response(200, json={"nodes": nodes})

    async def no_token() -> dict[str, str]:
        return {}

    runner_holder.set(
        RunnerClient(
            base_url="http://apis.test",
            timeout_s=1.0,
            read_timeout_s=1.0,
            caller_principal=None,
            auth=no_token,
            transport=httpx2.MockTransport(answer),
        )
    )
    try:
        cell = ("financingProvider", picked)
        read = await label_cells(
            [cell],
            read_nodes=read_graph_nodes,
            entity_columns=(cell[0],),
            expected=(DerivedUnread,),
        )
        token = cell_label.set(read.label)
        try:
            printed = key_text([cell])
        finally:
            cell_label.reset(token)
        batches.clear()
        executor = _Answers(
            describe_frame=[_view(values, coverage=["2015", "2020"])],
            write_component=[_WROTE],
        )
        drawn = await run_chart(
            {
                "frame_ref": DEU,
                "recipe": "table",
                "compare": "financingProvider",
                "show": [printed],
            },
            executor,
        )
        chart_batches = list(batches)
        filtered = await resolve_labels(
            "filter",
            {
                "frame_ref": DEU,
                "predicates": [
                    {"kind": "category_match", "column": "financingProvider", "values": [printed]}
                ],
            },
            _Answers(describe_frame=[_dimension_view(values)]),
        )
    finally:
        runner_holder.set(None)

    assert printed == "Country 239"
    assert drawn.ok, drawn.refusal
    assert _write_of(executor)["intent"]["select"]["financingProvider"] == [picked]
    assert isinstance(filtered, dict)
    assert filtered["predicates"][0]["values"] == [picked]
    assert sorted(dcid for batch in chart_batches for dcid in batch) == sorted(values)
    assert max(len(batch) for batch in chart_batches) <= NODE_BATCH_DCIDS


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(("spec_" + "a" * 32, "cv_" + "b" * 32), id="another-version"),
        pytest.param(None, id="same-version"),
    ],
)
@pytest.mark.parametrize("step", [False, True], ids=["chart", "step"])
async def test_a_frame_built_again_at_another_version_names_both_versions(
    read: tuple[str, str] | None, step: bool
) -> None:
    """presentation-mcp builds a frame it no longer holds again, and a create whose
    rebuild drew another version carries the sentence naming both (`frame_note`). The
    chart's answer states it on the line after its first, so a reader citing the chart
    cites the version it drew."""
    asked = DEU["content_version"]
    note = (
        None
        if read is None
        else rebuilt_note(
            DEU["spec_id"], asked, how="fetched again at its newest version", read=read
        )
    )
    payload = {"component_id": _STEP_ID, "revision": 1, "fact_summary": {}}
    written = _write_result(
        payload | ({FRAME_NOTE_KEY: note} if note else {}),
        write_token=_STEP_TOKEN,
        meta={RESOLVED_PAYLOAD_META_KEY: resolved_revision("line_chart")},
    )
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:3], coverage=["2015", "2020"])],
        write_component=[written],
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "table", "compare": "financingProvider"},
        executor,
        step=step,
    )

    assert result.ok, result.refusal
    lines = result.text.splitlines()
    if read is None:
        assert all(asked not in line for line in lines)
    else:
        assert lines[1] == note
        assert asked in lines[1] and f"{read[0]}, {read[1]}" in lines[1]


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param({"frame_ref": DEU, "recipe": "trend", "title": ""}, id="create"),
        pytest.param(
            {
                "component_id": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1",
                "write_token": "cmw_TheTokenTheRendererGot1",
                "title": "",
            },
            id="title-only-revise",
        ),
    ],
)
async def test_an_empty_title_is_refused_before_any_child_call(arguments: dict[str, Any]) -> None:
    """No card stores an empty title, so the chart refuses it as the caller's to correct
    and the platform never reads it as a fault of its own."""
    executor = _Answers()

    result = await run_chart(arguments, executor)

    assert (result.code, (result.refusal or {})["fix"]) == ("title_empty", {"argument": "title"})
    assert executor.tools() == []


_LONG = "c" * 201


@pytest.mark.parametrize(
    ("listed", "truncated", "show", "refused"),
    [
        pytest.param(_MEMBERS[:20], True, ["c" * 200], False, id="200-characters-unlisted"),
        pytest.param(_MEMBERS[:20], True, [_LONG], True, id="201-characters-unlisted"),
        pytest.param(_MEMBERS[:20], True, [""], True, id="empty"),
        pytest.param([*_MEMBERS[:19], _LONG], False, [_LONG], True, id="201-characters-held"),
        pytest.param([_LONG], False, GBR, True, id="201-characters-in-a-ranked-frame"),
    ],
)
async def test_a_show_value_no_select_can_name_is_refused_before_writing(
    listed: list[str], truncated: bool, show: Any, refused: bool
) -> None:
    """A select names a value of 1 to 200 characters, so a `show` value outside that
    length is the caller's to correct, listed, held by the frame or read off a ranked
    frame, and the platform never sees it to refuse as a fault of the chart's own."""
    views = [_view(_MEMBERS[:20], coverage=["2015", "2020"], truncated=truncated)]
    if isinstance(show, dict):
        views.append(_view(listed, coverage=["2015", "2020"]))
    else:
        views = [
            _view(listed, coverage=["2015", "2020"], truncated=truncated),
            _dimension_view(listed, truncated=True),
        ]
    executor = _Answers(describe_frame=views, write_component=[_WROTE])

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "table", "compare": "financingProvider", "show": show},
        executor,
    )

    assert ("write_component" in executor.tools()) is not refused
    if refused:
        assert result.code == "show_not_in_frame"
        assert (result.refusal or {})["fix"] == {"argument": "show"}
        assert _LONG not in (result.refusal or {})["message"]
    else:
        assert result.ok, result.refusal


async def test_a_frame_presentation_mcp_does_not_hold_keeps_its_own_words_on_a_fixed_year_chart() -> (
    None
):
    """The refusals of an unknown window are the chart's own (`chart_window`), so a
    `frame_unavailable` presentation-mcp answers to a write keeps the words it has always had,
    and advice to state the window's years, which a chart that states years has done."""
    lost = refusal_result(
        RefusalEnvelope(
            code="frame_unavailable",
            retry_mode=RetryMode.CORRECT_AND_RETRY,
            message="gone.",
            fix={},
        )
    )
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2023"])], write_component=[lost]
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "window": {"start": "2019", "end": "2022"}}, executor
    )

    assert result.refusal is not None
    assert result.refusal["code"] == "frame_unavailable"
    assert result.refusal["message"] == public_message(
        "write_component", "frame_unavailable", name="chart"
    )


# The 128 summed-variable gaps dfo-apis listed for the joined frame's card, of the 131
# that passed its cap of 100.
_GAPS = [f"steps.{step}.summed.variables.{n}.label" for step in ("s1", "s3") for n in range(64)]


@pytest.mark.parametrize("limit", [5, 25, 30, 4_000])
def test_a_logged_value_is_cut_to_its_limit(limit: int) -> None:
    """A cut value fits its limit, a limit too short for the count of cut characters
    included."""
    text = "x" * 5_000

    assert len(answers_._clipped(text, limit=limit)) == limit


@pytest.mark.parametrize(
    "detail",
    [
        pytest.param(
            "resolved payload failed structural validation: [...] is too long", id="short"
        ),
        pytest.param(
            f"resolved payload failed structural validation: {_GAPS!r} is too long", id="long"
        ),
    ],
)
async def test_a_write_the_platform_finds_schema_invalid_refuses_for_good_and_logs_its_pointer(
    detail: str, caplog: pytest.LogCaptureFixture
) -> None:
    """dfo-apis answered a joined frame's chart with `schema_invalid` at `/description/gaps`,
    a payload it minted, with `correct_and_retry`. The arguments passed the chart's own
    checks, so the caller is told not to repeat the call and sees no pointer into the
    payload; the seam gap's log line carries the platform's pointer and detail. A detail
    past the log's cap keeps its head and its tail, where the fault is named."""
    pointer = "/description/gaps"
    refused = _refusal_result(
        Refusal(
            error="schema_invalid",
            retry=RetryMode.CORRECT_AND_RETRY,
            detail=detail,
            pointer=pointer,
        ),
        tool="write_component",
    )
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2023"])], write_component=[refused]
    )

    with caplog.at_level(logging.WARNING, logger="harness.public_mcp.ops.answers"):
        result = await run_chart({"frame_ref": DEU, "recipe": "trend"}, executor)

    refusal = result.refusal or {}
    assert (refusal["code"], refusal["retry_mode"]) == ("schema_invalid", "do_not_retry")
    assert "pointer" not in refusal["fix"]
    [gap] = [r for r in caplog.records if "public seam gap" in r.getMessage()]
    assert gap.levelno == logging.WARNING
    line, _, logged = gap.getMessage().partition(" detail=")
    for key, value in (
        ("tool", "write_component"),
        ("code", "schema_invalid"),
        ("pointer", repr(pointer)),
    ):
        assert f" {key}={value}" in f" {line}", key
    assert len(logged) <= answers_._LOGGED_CHARS
    assert logged.startswith(repr(detail)[:100])
    assert logged.endswith(repr(detail)[-20:])
    assert (logged == repr(detail)) is (len(repr(detail)) <= answers_._LOGGED_CHARS)


_SECRET = "s3cr3t-pass"
_TREND = {"frame_ref": DEU, "recipe": "trend"}


@pytest.mark.parametrize(
    ("arguments", "pointer", "mode", "argument"),
    [
        pytest.param(
            {**_TREND, "title": "Aid by donor"}, "/title", "correct_and_retry", "title", id="title"
        ),
        pytest.param(_TREND, "/title", "do_not_retry", None, id="title-not-sent"),
        pytest.param(
            {**_TREND, "show": _MEMBERS[:2]},
            "/select/financingProvider/0",
            "correct_and_retry",
            "show",
            id="select-of-show",
        ),
        pytest.param(
            _TREND, "/select/financingProvider/0", "do_not_retry", None, id="select-dfo-picked"
        ),
        pytest.param(
            {**_TREND, "window": {"start": "2015", "end": "2023"}},
            "/window/start",
            "correct_and_retry",
            "window",
            id="window",
        ),
        pytest.param(_TREND, "/type", "correct_and_retry", "recipe", id="type-of-recipe"),
        pytest.param({"frame_ref": DEU}, "/type", "do_not_retry", None, id="type-by-default"),
        pytest.param(
            {"frame_ref": DEU, "recipe": "ranked_bar"},
            "/order",
            "do_not_retry",
            None,
            id="derived-order",
        ),
        pytest.param(
            {
                "frame_ref": DEU,
                "recipe": "headline",
                "compare": "financingProvider",
                "show": _MEMBERS[:1],
            },
            "/change/derivation",
            "do_not_retry",
            None,
            id="derived-change",
        ),
        # The form dfo-apis gives a fault in the component it minted once that
        # validation's pointers are rooted at `/component`.
        pytest.param(
            {**_TREND, "title": "Aid by donor"},
            "/component/title/text",
            "do_not_retry",
            None,
            id="minted-component",
        ),
        pytest.param(_TREND, "/", "do_not_retry", None, id="member-named-empty"),
    ],
)
async def test_a_schema_invalid_write_is_the_callers_only_where_its_arguments_set_the_value(
    arguments: dict[str, Any],
    pointer: str,
    mode: str,
    argument: str | None,
    caplog: pytest.LogCaptureFixture,
    held: Hold,
) -> None:
    """A pointer at a value the call's arguments set keeps the platform's mode and
    `fix.argument` names that argument. A pointer at a value DFO derived, or into the
    payload the platform minted, is DFO's fault, `do_not_retry`. Either way the seam gap
    is logged, with a URL's credentials in the detail cut out."""
    detail = f"value is too long; see https://user:{_SECRET}@store.example/x?token={_SECRET}"
    await held(DEU, _growing(_MEMBERS[:4], [str(year) for year in range(2015, 2024)]))
    refused = _refusal_result(
        Refusal(
            error="schema_invalid",
            retry=RetryMode.CORRECT_AND_RETRY,
            detail=detail,
            pointer=pointer,
        ),
        tool="write_component",
    )
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2023"])], write_component=[refused]
    )

    with caplog.at_level(logging.WARNING, logger="harness.public_mcp.ops.answers"):
        result = await run_chart(arguments, executor)

    # Each derived value the pointer names was written, so the row tests the rule.
    root = pointer.split("/")[1]
    if root in ("select", "order", "change"):
        assert root in _write_of(executor)["intent"], result.refusal
    refusal = result.refusal or {}
    assert (refusal["code"], refusal["retry_mode"]) == ("schema_invalid", mode)
    assert refusal["fix"].get("argument") == argument
    [gap] = [r for r in caplog.records if "public seam gap" in r.getMessage()]
    assert f" pointer={pointer!r}" in gap.getMessage()
    assert "store.example" in gap.getMessage()
    assert _SECRET not in gap.getMessage()


@pytest.mark.parametrize(
    ("error", "pointer", "retried"),
    [
        pytest.param("constraint_violation", "/change/basis", True, id="basis-unobserved"),
        pytest.param("binding_invalid", "/change/basis", True, id="basis-outside-frame"),
        pytest.param("binding_invalid", "/select/financingProvider", False, id="select"),
    ],
)
async def test_a_headline_whose_change_the_platform_refuses_is_written_without_it(
    held: Hold, caplog: pytest.LogCaptureFixture, error: str, pointer: str, retried: bool
) -> None:
    """A headline create refused at its change, the default DFO asked for, is sent once
    more with no change, with a warning, and draws, as Studio's `make_charts` draws it.
    A refusal pointing elsewhere stands with no second write."""
    await held(DEU, _growing(_MEMBERS[:4], [str(year) for year in range(2015, 2024)]))
    refused = _refusal_result(
        Refusal(error=error, retry=RetryMode.CORRECT_AND_RETRY, detail="refused", pointer=pointer),
        tool="write_component",
    )
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2023"])],
        write_component=[refused, _WROTE],
    )
    arguments = {
        "frame_ref": DEU,
        "recipe": "headline",
        "compare": "financingProvider",
        "show": _MEMBERS[:1],
    }

    with caplog.at_level(logging.WARNING, logger="harness.public_mcp.tools.chart.run"):
        result = await run_chart(arguments, executor)

    writes = [args["intent"] for tool, args in executor.calls if tool == "write_component"]
    assert ["change" in intent for intent in writes] == ([True, False] if retried else [True])
    assert result.ok is retried
    retries = [r for r in caplog.records if "refused the change" in r.getMessage()]
    assert len(retries) == (1 if retried else 0)
    if retried:
        # The card written without its change is drawn at its own period, not its basis.
        assert "window" not in writes[1]


@pytest.mark.parametrize(
    ("intent", "arguments", "sent"),
    [
        pytest.param({"frame_ref": DEU}, _TREND, {"frame_ref": "frame_ref"}, id="the-calls-frame"),
        pytest.param({"frame_ref": GBR}, _TREND, {}, id="a-replay-dfo-picked"),
        pytest.param(
            {"title": "Stored title"},
            {"component_id": "cmp_1", "recipe": "table"},
            {},
            id="a-stored-title-sent-again",
        ),
        pytest.param({"type": "line_chart"}, {"recipe": "table"}, {}, id="another-recipes-type"),
    ],
)
def test_a_written_value_is_the_callers_only_when_its_argument_set_it(
    intent: dict[str, Any], arguments: dict[str, Any], sent: dict[str, str]
) -> None:
    """A rolling card may be written on a replay of the frame the call named, a frame
    DFO picked, and a revise that creates a new card sends the stored title again, so
    a pointer at either names no argument."""
    assert chart._sent(intent, arguments) == sent


# ----------------------------------------------------------------------------
# Revising, with no chart state held


async def test_a_title_revise_in_a_fresh_process_reads_the_stored_chart_and_patches_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing in this process drew the chart: the revise reads the stored intent
    through `describe_component` and sends only the changed title. It reads no frame,
    so it reads no frame's mint record either."""
    verdicts: list[tuple[str, str]] = []

    async def frame_verdict(spec_id: str, content_version: str, **_: Any) -> Any:
        verdicts.append((spec_id, content_version))
        raise AssertionError("a title revise read a frame's verdict")

    monkeypatch.setattr(chart, "frame_verdict", frame_verdict)
    component = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
    replay = _Replay(
        {
            _key(
                "describe_component", {"component_id": component, "include_projection": "none"}
            ): _described(component, DEU_TREND)
        }
    )

    result = await run_chart(
        {
            "component_id": component,
            "write_token": "cmw_Su0XPAJuAnbLHSi2OA4haA",
            "title": "German ODA to Kenya",
        },
        replay,
    )

    assert result.ok, result.text
    assert [tool for tool, _ in replay.calls] == ["describe_component", "write_component"]
    assert replay.sent("write_component") == [
        {
            "intent": {"title": "German ODA to Kenya"},
            "component_id": component,
            "write_token": "cmw_Su0XPAJuAnbLHSi2OA4haA",
        }
    ]
    assert result.expansion == ("write_component",)
    assert verdicts == []


@pytest.mark.parametrize("step", [False, True], ids=["chart-tool", "run-steps-step"])
async def test_a_revise_matching_the_stored_chart_writes_nothing(step: bool) -> None:
    """The answer reads the stored chart again at the revision the first read named, as
    a write would answer, and carries its view and the payload naming its revision, so a
    view draws it, or reads it again. Its text is the chart's own, with no table."""
    component = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
    described = _described(component, DEU_TREND)
    view_state = {"view_state": {"rows": []}}
    table = TextContent(type="text", text="| year | value |")
    replay = _Replay(
        {
            _key(
                "describe_component", {"component_id": component, "include_projection": "none"}
            ): described,
            _key(
                "describe_component",
                {"component_id": component, "revision": 1}
                | ({} if step else {"attach_image": True}),
            ): ToolResult(
                content=[table, *described.content],
                meta={**(described.meta or {}), **view_state, **_RESOLVED},
            ),
        }
    )

    result = await run_chart(
        {"component_id": component, "write_token": "cmw_x", "title": DEU_TREND["title"]},
        replay,
        step=step,
    )

    assert result.ok
    assert replay.sent("write_component") == []
    assert result.expansion == ()
    assert result.structured_content is None
    assert result.meta == {**(described.meta or {}), **view_state, **_RESOLVED}
    assert table.text not in result.text
    # Outside a request the client is `UNDECLARED`, and the stored chart's stub revision
    # lays out no image, so neither answer promises a show.
    lead = (
        f"Line chart unchanged (component_id=`{component}`). {STEP_NO_VIEW}"
        if step
        else f"Line chart unchanged (component_id=`{component}`, revision 1). {NO_SHOW_CLAUSE} "
        f"{VALUES_FROM_DESCRIBE_CLAUSE}"
    )
    assert result.text.splitlines() == [
        lead,
        "The call matches the stored chart, so nothing was written.",
    ]
    assert (result.meta or {})[COMPONENT_META_KEY] == {"component_id": component, "revision": 1}


async def test_a_revise_matching_a_stored_chart_with_no_resolved_revision_is_withheld() -> None:
    """The no-change answer is the stored chart read again, and a read that carries no
    resolved revision has nothing to draw it from, so the revise refuses
    `resolved_revision_unavailable`. That call is the only one that shows the chart, so
    the refusal is not to be retried and names the component alone."""
    component = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
    described = _described(component, DEU_TREND)
    replay = _Replay(
        {
            _key(
                "describe_component", {"component_id": component, "include_projection": "none"}
            ): described,
            _key(
                "describe_component",
                {"component_id": component, "revision": 1, "attach_image": True},
            ): described,
        }
    )

    result = await run_chart(
        {"component_id": component, "write_token": "cmw_x" * 3, "title": DEU_TREND["title"]},
        replay,
    )

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.RESOLVED_REVISION_UNAVAILABLE
    assert result.refusal["retry_mode"] == RetryMode.DO_NOT_RETRY
    assert result.refusal["fix"] == {"component_id": component}
    assert "cmw_x" not in result.refusal["message"]
    assert replay.sent("write_component") == []


async def test_a_new_frame_ref_creates_a_new_component_from_the_stored_recipe() -> None:
    old = "cmp_01M8EAB06YRWBS25BP419FR6NW"
    stored = {**DEU_TREND, "title": "Bilateral ODA to Kenya"}
    replay = _Replay(
        {
            _key(
                "describe_component", {"component_id": old, "include_projection": "none"}
            ): _described(old, stored)
        }
    )

    result = await run_chart(
        {"component_id": old, "write_token": "cmw_MDTOf7Fz73I4K55hE928rg", "frame_ref": GBR},
        replay,
    )

    assert result.ok, result.text
    # The model sent only frame_ref; the stored recipe and title reach the new frame.
    assert replay.sent("write_component") == [{"intent": {**stored, "frame_ref": GBR}}]
    lead, note = result.text.splitlines()[:2]
    assert lead.startswith(
        "Line chart made (component_id=`cmp_01M8EAB14Y15ZC8GF1NZSQNVEJ`, revision 1, "
        "write_token=cmw_qAdtkaOkqA7Nutu5nrthKA)."
    )
    assert note.startswith("This is a new chart, since a revise cannot change")
    assert f"{old} is unchanged" in note


async def test_a_new_type_creates_a_new_component_with_the_same_frame_and_title() -> None:
    """write_component checks a patch against the stored type, so a trend redrawn as a
    ranked bar is a new component, as a live client recovers after that refusal."""
    old = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
    bar = {**DEU_TREND, "type": "bar_chart"}
    replay = _Replay(
        {
            _key(
                "describe_component", {"component_id": old, "include_projection": "none"}
            ): _described(old, DEU_TREND),
            _key("write_component", {"intent": bar}): _written("cmp_01BAR", "cmw_bar"),
        }
    )

    result = await run_chart(
        {"component_id": old, "write_token": "cmw_Su0XPAJuAnbLHSi2OA4haA", "recipe": "ranked_bar"},
        replay,
    )

    assert result.ok, result.text
    assert replay.sent("write_component") == [{"intent": bar}]
    assert "cannot change a chart's type" in result.text
    assert "component_id=cmp_01BAR, write_token=cmw_bar" in result.text


_RANKED_BAR = {
    "type": "bar_chart",
    "frame_ref": DEU,
    "select": {"financingProvider": _MEMBERS[:5]},
    "order": {"by": "value", "direction": "descending"},
}
_TREND = {"type": "line_chart", "frame_ref": DEU, "select": {"financingProvider": _MEMBERS[:5]}}
_YEARS = {"start": "2018", "end": "2020"}


_ONE_YEAR = {"start": "2022", "end": "2022"}
_AT_COVERAGE_END_WINDOW = {"start": "2022", "end": "2022"}


@pytest.mark.parametrize(
    ("stored", "recipe", "sent", "window"),
    [
        pytest.param(
            {**_RANKED_BAR, "window": _ONE_YEAR}, "trend", None, None, id="bar-year-to-trend"
        ),
        pytest.param(
            {**_RANKED_BAR, "window": _YEARS}, "trend", None, None, id="bar-years-to-trend"
        ),
        pytest.param(
            {**_TREND, "window": _YEARS},
            "ranked_bar",
            None,
            _AT_COVERAGE_END_WINDOW,
            id="trend-years-to-bar-derives-the-bars-period",
        ),
        pytest.param(
            {**_RANKED_BAR, "window": _ONE_YEAR},
            "trend",
            _ONE_YEAR,
            _ONE_YEAR,
            id="restated-window-survives",
        ),
    ],
)
async def test_a_new_type_derives_its_window_unless_the_call_restates_it(
    held: Hold,
    stored: dict[str, Any],
    recipe: str,
    sent: dict[str, Any] | None,
    window: dict[str, Any] | None,
) -> None:
    """A revise works out again every window it does not restate: a ranked bar
    redrawn as a trend over 2015-2022 draws every year, a trend redrawn as a ranked bar
    is drawn at the bar's own period, the latest its donors hold, and a window survives
    only when the call sends it again."""
    await held(DEU, _growing(_MEMBERS[:5], _years(2015, 2022)))
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[_view(_MEMBERS[:5], coverage=["2015", "2022"])],
        write_component=[_written("cmp_2", "cmw_2")],
    )
    arguments: dict[str, Any] = {"component_id": "cmp_1", "write_token": "cmw_1", "recipe": recipe}
    if sent is not None:
        arguments["window"] = sent

    result = await run_chart(arguments, executor)

    assert result.ok, result.text
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"].get("window") == window


_HEADLINE = {"type": "stat_card", "frame_ref": DEU, "select": {"financingProvider": _MEMBERS[0]}}


@pytest.mark.parametrize(
    ("stored", "recipe", "show", "drawn"),
    [
        pytest.param(
            _HEADLINE, "trend", None, _MEMBERS[22:], id="headline-to-trend-draws-the-largest"
        ),
        pytest.param(_TREND, "table", None, _MEMBERS[6:], id="trend-to-table-draws-the-largest"),
        pytest.param(
            _TREND, "table", _MEMBERS[:5], _MEMBERS[:5], id="trend-to-table-keeps-a-restated-show"
        ),
    ],
)
async def test_a_new_frame_or_type_derives_its_members_unless_the_call_restates_show(
    held: Hold, stored: dict[str, Any], recipe: str, show: Any, drawn: Any
) -> None:
    """A revise to a new type works out its members again, as a create does: past the
    cap, the largest at the period most of them hold, whatever the stored chart drew.
    The stored members survive only when the call sends them again as show."""
    await held(DEU, _growing(_MEMBERS, _years(2015, 2022)))
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[_view(_MEMBERS, coverage=["2015", "2022"])],
        write_component=[_written("cmp_2", "cmw_2")],
    )
    arguments: dict[str, Any] = {"component_id": "cmp_1", "write_token": "cmw_1", "recipe": recipe}
    if show is not None:
        arguments["show"] = show

    result = await run_chart(arguments, executor)

    assert result.ok, result.refusal
    assert sorted(_write_of(executor)["intent"]["select"]["financingProvider"]) == drawn
    assert ("largest" in result.text) is (show is None)


def _stored_chart(component_id: str, stored_intent: Mapping[str, Any]) -> ToolResult:
    """The stored chart a revise that changes nothing reads again to answer, carrying its
    resolved revision."""
    described = _described(component_id, stored_intent)
    return ToolResult(content=described.content, meta={**(described.meta or {}), **_RESOLVED})


async def _created(view: ToolResult, arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The intent a `/mcp` create of `arguments` on DEU writes, read from the frame the
    `held` fixture holds, as a revise then reads it back stored."""
    executor = _Answers(describe_frame=[view], write_component=[_WROTE])
    result = await run_chart({"frame_ref": DEU, **arguments}, executor)
    assert result.ok, result.text
    return {**_write_of(executor)["intent"]}


def _rising_then_reversed() -> dict[str, dict[str, float]]:
    """Thirty donors over 2015 to 2023, the last largest to 2022 and the first largest
    in 2023."""
    values = _growing(_MEMBERS, _years(2015, 2022))
    for n, donor in enumerate(_MEMBERS):
        values[donor]["2023"] = float(100 - n)
    return values


_CUT_ORDER_2023 = {"by": "value", "direction": "descending", "period": "2023"}
_LARGEST_FIRST = {"by": "value", "direction": "descending"}


@pytest.mark.parametrize(
    ("members", "sent", "drawn", "order"),
    [
        pytest.param("latest", {}, None, _LARGEST_FIRST, id="largest-at-the-old-end"),
        pytest.param("chosen", {}, None, None, id="chosen-and-not-restated"),
        pytest.param("chosen", {"show": _MEMBERS[10:15]}, None, None, id="chosen-and-restated"),
        pytest.param(
            "latest",
            {"compare": "financingProvider"},
            _MEMBERS[22:],
            {**_LARGEST_FIRST, "period": "2022"},
            id="compare-alone-reranks",
        ),
    ],
)
async def test_a_window_revise_keeps_the_members_unless_compare_is_named(
    held: Hold,
    members: str,
    sent: dict[str, Any],
    drawn: list[str] | None,
    order: dict[str, str] | None,
) -> None:
    """A trend of 30 donors drawn by `/mcp`, cut to the 8 largest in 2023 or of 5 the
    caller chose. A revise of its window to end in 2022 keeps the stored members, whoever
    chose them, though 2022's largest differ; a cut trend's order drops the period it
    ranked at, which the old window held. A revise naming the compare with no show works
    its members out again, the largest in 2022 read from the frame's rows."""
    await held(DEU, _rising_then_reversed())
    view = _view(_MEMBERS, coverage=["2015", "2023"])
    chosen = {"show": _MEMBERS[10:15]} if members == "chosen" else {}
    stored = await _created(view, {"recipe": "trend", "compare": "financingProvider", **chosen})
    assert stored.get("order") == (_CUT_ORDER_2023 if members == "latest" else None)
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )
    window = {"start": "2015", "end": "2022"}
    arguments = {"component_id": "cmp_1", "write_token": "cmw_1", "window": window, **sent}

    result = await run_chart(arguments, executor)

    assert result.ok, result.text
    intent = _write_of(executor)["intent"]
    assert intent["window"] == window
    if drawn is None:
        assert "select" not in intent
    else:
        assert sorted(intent["select"]["financingProvider"]) == drawn
    assert intent.get("order", stored.get("order")) == order


@pytest.mark.parametrize(
    ("sent", "patched"),
    [
        pytest.param({"show": _MEMBERS[:8]}, None, id="show-restated"),
        pytest.param({"compare": "financingProvider"}, None, id="compare-alone-same-cut"),
        pytest.param(
            {"show": _MEMBERS[:3]},
            {"select": {"stat_var": ODA, "financingProvider": _MEMBERS[:3]}, "order": None},
            id="show-other",
        ),
        pytest.param(
            {"window": {"start": "2015", "end": "2022"}},
            {"window": {"start": "2015", "end": "2022"}, "order": _LARGEST_FIRST},
            id="window-alone",
        ),
    ],
)
async def test_a_cut_trends_order_follows_the_members_a_revise_draws(
    held: Hold, sent: dict[str, Any], patched: dict[str, Any] | None
) -> None:
    """`/mcp` names no order, so every order it writes is derived. A cut trend revised
    with other members keeps the StatVar its select binds beside them and is ordered as
    a create with them is, with none; one revised with
    the same members, or with a window alone, keeps the stored order, its period only
    beside the window it ranked in. A show restating the stored members changes
    nothing, and so does a compare alone that cuts the same members at the same period
    and derives the same order."""
    await held(DEU, _rising_then_reversed())
    view = _view(_MEMBERS, coverage=["2015", "2023"])
    stored = await _created(view, {"recipe": "trend", "compare": "financingProvider"})
    assert (sorted(stored["select"]["financingProvider"]), stored["order"]) == (
        _MEMBERS[:8],
        _CUT_ORDER_2023,
    )
    executor = _Answers(
        describe_component=[_described("cmp_1", stored), _stored_chart("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart({"component_id": "cmp_1", "write_token": "cmw_1", **sent}, executor)

    assert result.ok, result.text
    if patched is None:
        assert "write_component" not in executor.tools()
        assert "unchanged" in result.text.splitlines()[0]
        assert "The call matches the stored chart, so nothing was written." in result.text
    else:
        assert _write_of(executor)["intent"] == patched


@pytest.mark.parametrize(
    ("sent", "patched"),
    [
        pytest.param(None, {}, id="unsent"),
        pytest.param(_YEARS, {}, id="restated"),
        pytest.param({}, {"window": _AT_COVERAGE_END_WINDOW}, id="cleared-derives-the-pin"),
    ],
)
async def test_a_ranked_bar_revise_keeps_its_window(
    held: Hold, sent: dict[str, Any] | None, patched: dict[str, Any]
) -> None:
    """A ranked bar the caller drew over 2018-2020 is retitled, its recipe restated,
    which names nothing it draws, so it keeps its window whether or not the call sends
    it again. A window of `{}` clears it, and the bar is pinned at the latest period its
    bars hold, as one created with no window is."""
    await held(DEU, _growing(_MEMBERS[:4], _years(2015, 2022)))
    view = _view(_MEMBERS[:4], coverage=["2015", "2022"])
    stored = await _created(
        view, {"recipe": "ranked_bar", "compare": "financingProvider", "window": _YEARS}
    )
    assert stored["window"] == _YEARS
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )
    arguments: dict[str, Any] = {
        "component_id": "cmp_1",
        "write_token": "cmw_1",
        "title": "x",
        "recipe": "ranked_bar",
    }
    if sent is not None:
        arguments["window"] = sent

    result = await run_chart(arguments, executor)

    assert result.ok, result.refusal
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"] == {"title": "x", **patched}


async def test_a_create_with_an_empty_window_writes_none(held: Hold) -> None:
    """A window naming neither end bounds nothing, so a create sending `{}` writes no
    window, as one sending none: dfo-apis reads a stated `{}` apart from no window."""
    await held(DEU, _growing(_MEMBERS[:4], _years(2015, 2022)))

    intent = await _created(
        _view(_MEMBERS[:4], coverage=["2015", "2022"]),
        {"recipe": "trend", "compare": "financingProvider", "window": {}},
    )

    assert "window" not in intent


@pytest.mark.parametrize("late", [False, True], ids=["each-holds-the-pin", "one-ends-early"])
async def test_a_members_revise_keeps_a_pinned_bars_window(held: Hold, late: bool) -> None:
    """A ranked bar of five donors pinned at 2022 is revised to five others, one of which
    may hold no value after 2020. The pin stays, and every member named is drawn."""
    values = _growing(_MEMBERS[:10], _years(2015, 2022))
    values[_MEMBERS[10]] = dict.fromkeys(_years(2015, 2020), 1.0)
    await held(DEU, values)
    view = _view(_MEMBERS[:11], coverage=["2015", "2022"])
    stored = await _created(
        view, {"recipe": "ranked_bar", "compare": "financingProvider", "show": _MEMBERS[:5]}
    )
    assert stored["window"] == {"start": "2022", "end": "2022"}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )
    show = [*_MEMBERS[5:9], _MEMBERS[10] if late else _MEMBERS[9]]

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "show": show}, executor
    )

    assert result.ok, result.text
    assert _write_of(executor)["intent"] == {"select": {"financingProvider": sorted(show)}}


class _NoCalls:
    """A Studio recorder for an edit whose frame holds its kinds and names no rolling
    frame, so the edit decides with no call of its own."""

    async def __call__(self, *, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError(f"the edit called {tool}({args})")


def _pinned_late() -> dict[str, dict[str, float]]:
    """Ten donors over 2015 to 2022, and an eleventh with no value after 2020."""
    values = _growing(_MEMBERS[:10], _years(2015, 2022))
    values[_MEMBERS[10]] = dict.fromkeys(_years(2015, 2020), 1.0)
    return values


_PARITY_ROWS = [
    pytest.param(
        _rising_then_reversed,
        {"recipe": "trend", "compare": "financingProvider"},
        {"show": _MEMBERS[:3]},
        id="cut-trend-other-members",
    ),
    pytest.param(
        _rising_then_reversed,
        {"recipe": "trend", "compare": "financingProvider"},
        {"window": {"start": "2015", "end": "2022"}},
        id="cut-trend-window",
    ),
    pytest.param(
        _pinned_late,
        {"recipe": "ranked_bar", "compare": "financingProvider", "show": _MEMBERS[:5]},
        {"show": [*_MEMBERS[5:9], _MEMBERS[10]]},
        id="pinned-bar-member-without-the-pin",
    ),
    pytest.param(
        _pinned_late,
        {"recipe": "ranked_bar", "compare": "financingProvider", "show": _MEMBERS[:5]},
        {"window": {"start": "2019", "end": "2019"}},
        id="pinned-bar-window",
    ),
    pytest.param(
        _pinned_late,
        {"recipe": "headline", "compare": "financingProvider", "show": [_MEMBERS[2]]},
        {"window": {"start": "2018", "end": "2021"}},
        id="headline-window",
    ),
    pytest.param(
        _pinned_late,
        {"recipe": "headline", "compare": "financingProvider", "show": [_MEMBERS[2]]},
        {"window": {"start": "2018", "end": "2021"}, "stored_change": "none"},
        id="headline-stored-without-change-window",
    ),
    pytest.param(
        _pinned_late,
        {"recipe": "headline", "compare": "financingProvider", "show": [_MEMBERS[2]]},
        {"show": [_MEMBERS[3]], "stored_change": "difference"},
        id="headline-stored-difference-other-member",
    ),
    pytest.param(
        _pinned_late,
        {"recipe": "headline", "compare": "financingProvider", "show": [_MEMBERS[2]]},
        {"window": {"start": "2018", "end": "2021"}, "stored_change": "difference"},
        id="headline-stored-difference-window",
    ),
]


@pytest.mark.parametrize(("values", "created", "sent"), _PARITY_ROWS)
async def test_studio_and_mcp_revise_a_card_alike(
    held: Hold,
    values: Callable[[], dict[str, dict[str, float]]],
    created: dict[str, Any],
    sent: dict[str, Any],
) -> None:
    """A card `/mcp` drew is revised by `/mcp`'s `chart` and by Studio's Edit Card, each
    naming the same members (`show` on `/mcp`; the `select` holding them in Studio, as
    its edit model drafts it, with no order) or the same window, over the frame's rows. Both decide through
    `harness.cards.charts.intent`, so both write the same patch: a cut line's members and
    order, a pinned bar's window kept beside a member holding no value at the pin, and
    a headline's change worked out again over its new window. A headline stored with no
    change, as Studio can store one, gains none from a revise in place on either, and
    one stored with a change of its own derivation and basis keeps them, its basis
    worked out again over a new window (`harness.cards.charts.revise.revised_change`)."""
    sent = dict(sent)
    stored_change = sent.pop("stored_change", None)
    await held(DEU, values())
    donors = sorted(values())
    view = _view(donors, coverage=["2015", "2023" if "2023" in values()[donors[0]] else "2022"])
    stored = await _created(view, created)
    if stored_change == "none":
        stored = {key: value for key, value in stored.items() if key != "change"}
    elif stored_change == "difference":
        stored = {**stored, "change": {**stored["change"], "derivation": "difference"}}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored), _stored_chart("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )
    result = await run_chart({"component_id": "cmp_1", "write_token": "cmw_1", **sent}, executor)
    assert result.ok, result.text
    mcp_patch = _write_of(executor)["intent"]

    patch: dict[str, Any] = {}
    if "show" in sent:
        # A stat card binds its one member as a value, as Studio's edit model drafts it.
        members = sent["show"][0] if created["recipe"] == "headline" else list(sent["show"])
        patch["select"] = {**stored["select"], "financingProvider": members}
    if "window" in sent:
        patch["window"] = sent["window"]
    edit = decide.drafted_edit(stored, patch=patch, recreate=None)
    described = {"outcome": "ok", "view": json.loads(view.content[0].text)}
    studio = await decide.decided_edit(
        _NoCalls(),  # ty: ignore[invalid-argument-type] -- an edit that makes no call
        component_id="cmp_1",
        stored=stored,
        edit=edit,
        drafted=patch,
        recreate=False,
        viewed=described,
        write_deadline_s=60.0,
    )

    assert isinstance(studio, decide.EditDecided), studio
    assert studio.patch == mcp_patch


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
    and one whose frame's manifest is gone is drawn largest first."""
    ref = {"spec_id": "ops_" + "e" * 32, "content_version": "ocv_" + "e" * 32}
    members = _MEMBERS[:count]
    held = None
    if ranking is not None:
        held = PlanRanking(
            column="financingProvider",
            direction=ranking,
            ranked_frame=FrameRef(**ref),
            ranked_column="financingProvider",
        )
    _serve_derived(monkeypatch, "financingProvider", members, ODA, kinds=True, ranking=held)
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

    if count <= cap:

        async def gone(ref: FrameRef) -> Any:
            raise DerivedUnread(code="artifact_expired", retryable=False, detail=ref.spec_id)

        with monkeypatch.context() as patched:
            for read in ("derived_file", "derived_ranking"):
                patched.setattr(frame_rows, read, gone)
            unranked = _Answers(describe_frame=[view], write_component=[_WROTE])
            result = await run_chart({"frame_ref": ref, "recipe": "ranked_bar"}, unranked)
        assert result.ok, result.text
        assert _write_of(unranked)["intent"]["order"]["direction"] == "descending"

    async def unheld(ref: FrameRef) -> Any:
        raise DerivedUnread(code="upstream_error", retryable=True, detail=ref.spec_id)

    for read in ("derived_file", "derived_ranking"):
        monkeypatch.setattr(frame_rows, read, unheld)
    unread = await run_chart(
        {"frame_ref": ref, "recipe": "ranked_bar"}, _Answers(describe_frame=[view])
    )
    assert (unread.refusal or {})["code"] == "service_unavailable"


@pytest.mark.parametrize(
    ("members", "changed"),
    [
        pytest.param(_MEMBERS[:3], False, id="members-restated"),
        pytest.param(_MEMBERS[:2], True, id="other-members"),
    ],
)
async def test_studios_edit_of_a_card_stored_beside_its_span_patches_the_window_only_beside_a_change(
    held: Hold, members: list[str], changed: bool
) -> None:
    """A card stored on a frame of the one period 2015/2022 with a window covering it is
    drawn by `decide` with none. Studio's edit restating its members writes no patch, and
    one changing them patches the window null beside the new select, as `/mcp` does."""
    await held(DEU, _growing(_MEMBERS[:3], [_SPAN]))
    view = _view(_MEMBERS[:3], coverage=[_SPAN, _SPAN])
    stored = {
        **await _created(
            view,
            {"recipe": "ranked_bar", "compare": "financingProvider", "show": _MEMBERS[:3]},
        ),
        "window": {"start": "2015", "end": "2022"},
    }
    patch = {"select": {**stored["select"], "financingProvider": members}}

    studio = await decide.decided_edit(
        _NoCalls(),  # ty: ignore[invalid-argument-type] -- an edit that makes no call
        component_id="cmp_1",
        stored=stored,
        edit=decide.drafted_edit(stored, patch=patch, recreate=None),
        drafted=patch,
        recreate=False,
        viewed={"outcome": "ok", "view": json.loads(view.content[0].text)},
        write_deadline_s=60.0,
    )

    assert isinstance(studio, decide.EditDecided), studio
    assert studio.patch == ({"select": patch["select"], "window": None} if changed else {})


async def _studio_edit_on_span(
    held: Hold,
    patch: dict[str, Any],
    *,
    plural: bool = False,
    stored_window: dict[str, Any] | None = None,
) -> Any:
    """Studio's decision of `patch` over a ranked bar of three members stored on a frame
    whose rows all cover the one period `_SPAN`, with the window `stored_window` when
    given, over a view marking its donors `plural` when asked."""
    await held(DEU, _growing(_MEMBERS[:3], [_SPAN]))
    view = _view(_MEMBERS[:3], coverage=[_SPAN, _SPAN], plural=plural)
    stored = await _created(
        view, {"recipe": "ranked_bar", "compare": "financingProvider", "show": _MEMBERS[:3]}
    )
    if stored_window is not None:
        stored = {**stored, "window": stored_window}
    return await decide.decided_edit(
        _NoCalls(),  # ty: ignore[invalid-argument-type] -- an edit that makes no call
        component_id="cmp_1",
        stored=stored,
        edit=decide.drafted_edit(stored, patch=patch, recreate=None),
        drafted=patch,
        recreate=False,
        viewed={"outcome": "ok", "view": json.loads(view.content[0].text)},
        write_deadline_s=60.0,
    )


@pytest.mark.parametrize("plural", [False, True])
async def test_studios_edit_of_a_card_to_one_series_on_a_span_frame_names_the_types_to_change_to(
    held: Hold, plural: bool
) -> None:
    """A ranked bar narrowed to one member, named bare, on a frame of one span draws one bar, so the
    edit is refused before any write with a sentence naming the card types that draw it,
    never the bar chart refused, whether or not the frame holds a dimension to compare."""
    studio = await _studio_edit_on_span(
        held,
        {"select": {"stat_var": "dcid:Aid", "financingProvider": _MEMBERS[0]}},
        plural=plural,
    )

    assert isinstance(studio, dict), studio
    assert studio["refusal"]["code"] == HarnessCode.FRAME_HOLDS_ONE_SPAN
    assert studio["sentence"] == (
        "This bar chart's data covers one span, so change the card type to a table or a stat card."
    )


async def test_studios_edit_of_a_window_inside_a_span_asks_for_years_that_hold_it_all(
    held: Hold,
) -> None:
    """A window holding part of the one span a frame's rows cover is refused with a
    sentence naming the span and asking for years that hold all of it."""
    studio = await _studio_edit_on_span(held, {"window": {"start": "2021", "end": "2022"}})

    assert isinstance(studio, dict), studio
    assert studio["refusal"]["fix"]["argument"] == "window"
    assert studio["sentence"] == (
        f"The card's data covers one span, {_SPAN}, so choose years that hold all of it."
    )


async def test_studios_edit_of_members_alone_says_nothing_of_a_stored_window_written_as_none(
    held: Hold,
) -> None:
    """A card stored with a window covering its frame's one span is written with none when
    its members change, though the edit asked for no years, so the reply says nothing
    of them."""
    studio = await _studio_edit_on_span(
        held,
        {"select": {"stat_var": "dcid:Aid", "financingProvider": _MEMBERS[:2]}},
        stored_window={"start": "2014", "end": "2023"},
    )

    assert isinstance(studio, decide.EditDecided), studio
    assert studio.patch["window"] is None
    assert studio.sentence == ""


async def test_studios_edit_of_a_window_a_span_frame_holds_whole_says_it_was_left_out(
    held: Hold,
) -> None:
    """The latest four periods of a frame of one span hold the span whole, so the card
    shows the span and the edit's reply says the years asked for were left out."""
    window = {
        "start": {"anchor": "latest", "offset": -3},
        "end": {"anchor": "latest", "offset": 0},
    }

    studio = await _studio_edit_on_span(held, {"window": window})

    assert isinstance(studio, decide.EditDecided), studio
    assert studio.sentence == (
        "The card shows the whole span its data covers, so the years asked for were left out."
    )


@pytest.mark.parametrize("change", ["unnamed", "null"])
async def test_studio_and_mcp_retype_a_card_to_a_headline_alike(held: Hold, change: str) -> None:
    """A trend `/mcp` drew is made a headline of one of its donors, by `/mcp`'s `chart`
    with the headline recipe and by Studio's Edit Card with a stat card recreate naming
    no change. Each builds the headline new, so each states the default change over
    the same window (`harness.cards.charts.revise.new_headline_change`), and both write the
    same intent. A Studio recreate naming `change` null asks for the value alone, which
    `/mcp` cannot ask, and states none."""
    await held(DEU, _pinned_late())
    view = _view(sorted(_pinned_late()), coverage=["2015", "2022"])
    stored = await _created(
        view, {"recipe": "trend", "compare": "financingProvider", "show": _MEMBERS[:3]}
    )
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_2", "cmw_2")],
    )
    result = await run_chart(
        {
            "component_id": "cmp_1",
            "write_token": "cmw_1",
            "recipe": "headline",
            "show": [_MEMBERS[2]],
        },
        executor,
    )
    assert result.ok, result.text
    mcp_intent = _write_of(executor)["intent"]

    # Studio's route gives a rebuild its change before deciding it
    # (`harness.studio.edit.decide.retyped`).
    recreate = decide.retyped(
        {
            "type": "stat_card",
            "select": {**stored["select"], "financingProvider": _MEMBERS[2]},
            **({"change": None} if change == "null" else {}),
        },
        stored,
    )
    studio = await decide.decided_edit(
        _NoCalls(),  # ty: ignore[invalid-argument-type] -- an edit that makes no call
        component_id="cmp_1",
        stored=stored,
        edit=decide.drafted_edit(stored, patch=None, recreate=recreate),
        drafted=recreate,
        recreate=True,
        viewed={"outcome": "ok", "view": json.loads(view.content[0].text)},
        write_deadline_s=60.0,
    )

    assert isinstance(studio, decide.EditDecided), studio
    assert mcp_intent["change"]["derivation"] == "percent_change"
    if change == "null":
        assert studio.written.get("change") is None
    else:
        assert studio.written == mcp_intent


async def test_studios_retype_to_a_headline_states_its_change_from_the_rows_decide_reads(
    held: Hold,
) -> None:
    """Studio's rebuild of a trend as a headline leaves its change to `decide`, which
    states it in the unit of the rows it reads: a frame whose view lists a percent unit
    but whose bound rows hold a currency keeps the percent change."""
    await held(DEU, _pinned_late())
    view = _view(sorted(_pinned_late()), coverage=["2015", "2022"], unit="Percent")
    stored = await _created(
        view, {"recipe": "trend", "compare": "financingProvider", "show": _MEMBERS[:3]}
    )
    raw = json.loads(view.content[0].text)
    recreate = decide.retyped(
        {
            "type": "stat_card",
            "select": {**stored["select"], "financingProvider": _MEMBERS[2]},
            "window": {"start": "2018", "end": "2021"},
        },
        stored,
    )

    studio = await decide.decided_edit(
        _NoCalls(),  # ty: ignore[invalid-argument-type] -- an edit that makes no call
        component_id="cmp_1",
        stored=stored,
        edit=decide.drafted_edit(stored, patch=None, recreate=recreate),
        drafted=recreate,
        recreate=True,
        viewed={"outcome": "ok", "view": raw},
        write_deadline_s=60.0,
    )

    assert isinstance(studio, decide.EditDecided), studio
    assert studio.written["change"] == {
        "derivation": "percent_change",
        "basis": ["2018", "2021"],
    }


@pytest.mark.parametrize(
    ("units", "select", "change", "derivation"),
    [
        pytest.param(["Percent"], {}, "percent_change", "difference", id="share"),
        pytest.param(
            ["USD", "Percent"],
            {"unit": "Percent"},
            "percent_change",
            "difference",
            id="share-named",
        ),
        pytest.param(["USD", "Percent"], {}, "percent_change", "percent_change", id="unit-unknown"),
        pytest.param(["USD"], {}, "percent_change", "percent_change", id="currency"),
        pytest.param(["Percent"], {}, None, None, id="share-no-derivation"),
    ],
)
def test_a_drafted_studio_write_states_a_shares_change_from_its_frames_view(
    units: list[str], select: dict[str, Any], change: str | None, derivation: str | None
) -> None:
    """A Studio draft written with no `decide`, such as a rebuild over rows that went
    unread, states its change in the unit the view of the frame it is written on gives
    its select: a difference on a share. A view of several units and a select naming
    none leaves the change as drafted, as does a change naming no derivation, which
    reads as a difference already."""
    view = {"dimensions": [{"name": "unit", "values": units, "total_count": len(units)}]}
    basis = {"basis": ["2018", "2021"]}
    drafted = {**basis, **({"derivation": change} if change else {})}
    draft_select = {"stat_var": ODA, **select}

    stated = decide.stated_draft(
        {"type": "stat_card", "select": draft_select, "change": drafted}, draft_select, view
    )

    assert stated["change"] == {**basis, **({"derivation": derivation} if derivation else {})}


_HEADLINE_WINDOW = {"start": "2018", "end": "2021"}


@pytest.mark.parametrize(
    ("stored_change", "stored_window", "window", "change"),
    [
        pytest.param(False, None, _HEADLINE_WINDOW, None, id="stored-without-a-change-gains-none"),
        pytest.param(
            True,
            None,
            _HEADLINE_WINDOW,
            {"derivation": "percent_change", "basis": ["2018", "2021"]},
            id="stored-change-moves-with-the-window",
        ),
        pytest.param(
            True,
            _HEADLINE_WINDOW,
            {},
            {"derivation": "percent_change", "basis": ["2018", "2021"]},
            id="cleared-window-keeps-the-stored-basis",
        ),
    ],
)
async def test_a_headline_revise_adds_no_change_the_card_was_stored_without(
    held: Hold,
    stored_change: bool,
    stored_window: dict[str, str] | None,
    window: dict[str, str],
    change: dict[str, Any] | None,
) -> None:
    """A revise in place adds no change the request did not ask for: a headline stored
    with no change, revised to another window, is written with none, as Studio's Edit
    Card writes it. One stored with a change has it worked out again over the new
    window, and keeps its basis when the revise clears the window, which states no
    new ends (`harness.cards.charts.revise.revised_change`)."""
    await held(DEU, _pinned_late())
    view = _view(sorted(_pinned_late()), coverage=["2015", "2022"])
    created = {"recipe": "headline", "compare": "financingProvider", "show": [_MEMBERS[2]]}
    stored = await _created(
        view, {**created, "window": stored_window} if stored_window else created
    )
    if not stored_change:
        stored = {key: value for key, value in stored.items() if key != "change"}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "window": window}, executor
    )

    assert result.ok, result.text
    patch = _write_of(executor)["intent"]
    assert patch["window"] == (window or None)
    assert {**stored, **patch}.get("change") == change


@pytest.mark.parametrize("stored_change", [False, True], ids=["without-a-change", "with-one"])
async def test_a_headline_revised_to_another_frame_keeps_its_change(
    held: Hold, stored_change: bool
) -> None:
    """A headline revised to another frame is a new component, but a revise all the
    same: it keeps the change stored, and gains none it was stored without, as the
    recipe's description says (`harness.cards.charts.revise.revised_change`)."""
    await held(DEU, _pinned_late())
    await held(GBR, _pinned_late())
    view = _view(sorted(_pinned_late()), coverage=["2015", "2022"])
    stored = await _created(
        view, {"recipe": "headline", "compare": "financingProvider", "show": [_MEMBERS[2]]}
    )
    if not stored_change:
        stored = {key: value for key, value in stored.items() if key != "change"}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_2", "cmw_2")],
    )

    result = await run_chart(
        {
            "component_id": "cmp_1",
            "write_token": "cmw_1",
            "frame_ref": GBR,
            "show": [_MEMBERS[2]],
        },
        executor,
    )

    assert result.ok, result.text
    written = _write_of(executor)["intent"]
    assert written["frame_ref"] == GBR
    assert written.get("change") == stored.get("change")


@pytest.mark.parametrize(
    ("last", "stored_window", "named", "stored_basis", "window", "basis", "cleared"),
    [
        pytest.param(
            2020,
            None,
            None,
            ["2021", "2022"],
            {"start": "2019", "end": "2020"},
            ["2019", "2020"],
            False,
            id="coverage-lacks-the-basis",
        ),
        pytest.param(
            2024,
            None,
            None,
            ["2021", "2022"],
            {"start": "2023", "end": "2024"},
            ["2023", "2024"],
            False,
            id="later-frame-draws-its-own-latest",
        ),
        pytest.param(
            2022,
            _HEADLINE_WINDOW,
            None,
            ["2018", "2021"],
            {"start": "2021", "end": "2022"},
            ["2021", "2022"],
            False,
            id="stored-window-dropped",
        ),
        pytest.param(
            2022,
            _HEADLINE_WINDOW,
            _HEADLINE_WINDOW,
            ["2018", "2021"],
            _HEADLINE_WINDOW,
            ["2018", "2021"],
            False,
            id="coverage-holds-the-basis",
        ),
        pytest.param(
            2024,
            _HEADLINE_WINDOW,
            None,
            ["2018", "2021"],
            {"start": "2023", "end": "2024"},
            ["2023", "2024"],
            True,
            id="stored-without-a-window-draws-its-own-latest",
        ),
    ],
)
async def test_a_headline_revised_to_another_frame_keeps_a_basis_only_that_frame_holds(
    held: Hold,
    last: int,
    stored_window: dict[str, str] | None,
    named: dict[str, str] | None,
    stored_basis: list[str],
    window: dict[str, str],
    basis: list[str],
    cleared: bool,
) -> None:
    """A headline revised onto another frame keeps its derivation. Its basis was
    derived over the window it was drawn under, so it stays only where the revise
    names that window again and the new frame's coverage holds it, as on a constant
    price sibling covering the same years. A revise naming no window draws the new
    frame's latest period, and the basis is derived again there, from the period
    before it, also for a card stored with its window cleared, which keeps a basis of
    fixed periods in place."""
    await held(DEU, _pinned_late())
    other = _growing(_MEMBERS[:10], _years(2015, last))
    await held(GBR, other)
    created = {"recipe": "headline", "compare": "financingProvider", "show": [_MEMBERS[2]]}
    stored = await _created(
        _view(sorted(_pinned_late()), coverage=["2015", "2022"]),
        {**created, "window": stored_window} if stored_window else created,
    )
    assert stored["change"]["basis"] == stored_basis
    if cleared:
        # The state an in-place revise with `window: {}` leaves behind.
        stored = {**stored, "window": None}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[_view(sorted(other), coverage=["2015", str(last)])],
        write_component=[_written("cmp_2", "cmw_2")],
    )
    asked = {"window": named} if named else {}

    result = await run_chart(
        {
            "component_id": "cmp_1",
            "write_token": "cmw_1",
            "frame_ref": GBR,
            "show": [_MEMBERS[2]],
            **asked,
        },
        executor,
    )

    assert result.ok, result.text
    written = _write_of(executor)["intent"]
    assert written["frame_ref"] == GBR
    assert written.get("window") == window
    assert written["change"] == {**stored["change"], "basis": basis}


_LOWERED = ChartLimits(
    line_chart_series=3, series_per_component=5, table_rows=40, points_per_series=7
)


@pytest.mark.parametrize(
    ("follow", "drawn"),
    [
        pytest.param({"show": _MEMBERS[:3]}, _MEMBERS[:3], id="show-fewer"),
        pytest.param({"compare": "financingProvider"}, _MEMBERS[2:5], id="compare-alone"),
    ],
)
async def test_a_stored_list_over_a_lowered_cap_is_refused_as_a_revise_and_its_fix_draws(
    held: Hold, monkeypatch: pytest.MonkeyPatch, follow: dict[str, Any], drawn: list[str]
) -> None:
    """A trend stored listing five donors is revised to a new window under a release
    drawing three lines. The stored list is refused `show_over_cap`, in words naming the
    stored chart's list and the two fixes; the revise that follows either fix is drawn."""
    await held(DEU, _growing(_MEMBERS[:5], _years(2016, 2022)))
    view = _view(_MEMBERS[:5], coverage=["2016", "2022"])
    stored = await _created(view, {"recipe": "trend", "compare": "financingProvider"})
    admit(monkeypatch, _LOWERED)
    window = {"start": "2018", "end": "2022"}

    def revised() -> _Answers:
        return _Answers(
            describe_component=[_described("cmp_1", stored)],
            describe_frame=[view],
            write_component=[_written("cmp_1", "cmw_1")],
        )

    handle = {"component_id": "cmp_1", "write_token": "cmw_1", "window": window}
    refused = await run_chart(handle, revised())
    followed = revised()
    result = await run_chart({**handle, **follow}, followed)

    refusal = refused.refusal or {}
    assert (refusal["code"], refusal["fix"]) == ("show_over_cap", {"argument": "show", "cap": 3})
    assert "The stored chart lists 5 providers, more than the 3" in refusal["message"]
    assert "or send compare alone to draw" in refusal["message"]
    assert result.ok, result.text
    intent = _write_of(followed)["intent"]
    assert sorted(intent["select"]["financingProvider"]) == drawn
    assert intent["window"] == window


async def test_a_show_over_the_cap_on_a_revise_offers_compare_alone(held: Hold) -> None:
    """A revise sending a show of ten donors to a trend, which draws eight, is refused
    `show_over_cap`. Leaving show out of a revise keeps the stored members, so the words
    offer compare alone."""
    await held(DEU, _growing(_MEMBERS[:12], _years(2016, 2022)))
    view = _view(_MEMBERS[:12], coverage=["2016", "2022"])
    stored = await _created(
        view, {"recipe": "trend", "compare": "financingProvider", "show": _MEMBERS[:3]}
    )
    executor = _Answers(describe_component=[_described("cmp_1", stored)], describe_frame=[view])

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "show": _MEMBERS[:10]}, executor
    )

    refusal = result.refusal or {}
    assert (refusal["code"], refusal["fix"]) == ("show_over_cap", {"argument": "show", "cap": 8})
    assert "and show names 10. Name fewer, or send compare alone to draw" in refusal["message"]


@pytest.mark.parametrize(
    ("recipe", "intent"),
    [
        pytest.param(None, {"select": {"stat_var": ODA}}, id="in-place"),
        pytest.param("table", {"type": "table", "select": {"stat_var": ODA}}, id="new-recipe"),
    ],
)
async def test_a_compare_naming_the_years_draws_one_series_on_a_revise(
    held: Hold, recipe: str | None, intent: dict[str, Any]
) -> None:
    """A compare naming the period axis binds no dimension, as on a create, so the revise
    draws the frame's one StatVar: in place it patches that select, and with a new recipe
    it creates a chart of it, never one compared by the stored donors."""
    await held(DEU, _growing(_MEMBERS[:1], _years(2016, 2022)))
    view = _view(_MEMBERS[:1], coverage=["2016", "2022"])
    stored = await _created(view, {"recipe": "trend", "compare": "financingProvider"})
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )
    arguments = {"component_id": "cmp_1", "write_token": "cmw_1", "compare": "year"}
    if recipe is not None:
        arguments["recipe"] = recipe

    result = await run_chart(arguments, executor)

    assert result.ok, result.text
    written = _write_of(executor)["intent"]
    assert {key: written.get(key) for key in intent} == intent


async def test_a_cut_of_a_chart_with_its_series_unbound_names_the_dimension_cut(
    held: Hold,
) -> None:
    """A Studio line chart binding the StatVar alone draws every donor. A `/mcp` window
    revise of it over thirty donors is cut to the eight largest, and the answer names
    the donors' dimension."""
    stored = {"type": "line_chart", "frame_ref": DEU, "select": {"stat_var": ODA}}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[_view(_MEMBERS, coverage=["2015", "2022"])],
        write_component=[_written("cmp_1", "cmw_1")],
    )
    await held(DEU, _growing(_MEMBERS, _years(2015, 2022)))
    window = {"start": "2016", "end": "2022"}

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "window": window}, executor
    )

    assert result.ok, result.text
    assert "It shows the 8 largest of the 30 providers" in result.text


@pytest.mark.parametrize(
    "order",
    [{"by": "label", "direction": "ascending"}, {"by": "value"}],
    ids=["by-label", "no-direction"],
)
async def test_a_window_revise_keeps_a_stored_order_it_cannot_state(
    held: Hold, order: dict[str, str]
) -> None:
    """An order another writer stored, by label or with no direction, is one `/mcp`
    cannot write; a window revise names no members, so it leaves that order as stored."""
    await held(DEU, _growing(_MEMBERS[:5], _years(2015, 2022)))
    view = _view(_MEMBERS[:5], coverage=["2015", "2022"])
    stored = {
        **await _created(view, {"recipe": "trend", "compare": "financingProvider"}),
        "order": order,
    }
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )
    window = {"start": "2018", "end": "2022"}

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "window": window}, executor
    )

    assert result.ok, result.text
    assert _write_of(executor)["intent"] == {"window": window}


async def test_a_revise_restating_a_window_with_a_null_end_changes_nothing(held: Hold) -> None:
    """A chart stored with a window whose end is null draws from its start. A revise
    restating its members compares that window as the window it bounds, so it changes
    nothing."""
    await held(DEU, _growing(_MEMBERS[:5], _years(2015, 2022)))
    view = _view(_MEMBERS[:5], coverage=["2015", "2022"])
    created = await _created(
        view, {"recipe": "trend", "compare": "financingProvider", "window": {"start": "2018"}}
    )
    stored = {**created, "window": {"start": "2018", "end": None}}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored), _stored_chart("cmp_1", stored)],
        describe_frame=[view],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "show": _MEMBERS[:5]}, executor
    )

    assert result.ok, result.text
    assert "write_component" not in executor.tools()


@pytest.mark.parametrize(
    "restated",
    [{}, {"recipe": "headline"}, {"recipe": "headline", "frame_ref": DEU}],
    ids=["title-alone", "stored-recipe", "stored-recipe-and-frame"],
)
async def test_a_title_revise_keeps_a_headlines_value_and_reads_no_frame(
    restated: dict[str, Any],
) -> None:
    """A revise works out again only what depends on what it changes: a new title
    keeps the stored select and window, so a headline on Kenya stays on Kenya, with no
    `describe_frame` that could refuse. A recipe and frame_ref equal to the stored ones
    name nothing the chart draws, so a call restating them reads no frame either."""
    stored = {
        "type": "stat_card",
        "frame_ref": DEU,
        "select": {"financingProvider": "country/KEN"},
        "window": _YEARS,
        "title": "Kenya",
    }
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "title": "Kenya's ODA", **restated},
        executor,
    )

    assert result.ok, result.refusal
    assert {"describe_frame", "get_data"}.isdisjoint(executor.tools())
    assert executor.tools() == ["describe_component", "write_component"]
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"] == {"title": "Kenya's ODA"}


_PERCENT_CHANGE = {"derivation": "percent_change", "basis": ["2018", "2020"]}
_POINTS_CHANGE = {"change": {"derivation": "difference", "basis": ["2018", "2020"]}}


def _one_series(unit: str) -> dict[str, Any]:
    """A stat card's `fact_summary`, its one series in `unit`."""
    return {"series": [{"id": "s_1", "coordinates": {"unit": unit}}], "unit": unit}


@pytest.mark.parametrize(
    ("unit", "summary", "change", "patch"),
    [
        pytest.param({"unit": "Percent"}, None, _PERCENT_CHANGE, _POINTS_CHANGE, id="share"),
        pytest.param(
            {}, _one_series("Percent"), _PERCENT_CHANGE, _POINTS_CHANGE, id="summary-share"
        ),
        pytest.param(
            {}, _one_series("dcid:SDG_PERCENT"), _PERCENT_CHANGE, _POINTS_CHANGE, id="summary-sdg"
        ),
        pytest.param({"unit": "USD"}, None, _PERCENT_CHANGE, {}, id="currency"),
        pytest.param({}, _one_series("CurrencyUSD"), _PERCENT_CHANGE, {}, id="summary-currency"),
        pytest.param({}, None, _PERCENT_CHANGE, {}, id="several-series"),
        pytest.param(
            {},
            {**_one_series("Percent"), "series_truncated": True},
            _PERCENT_CHANGE,
            {},
            id="summary-cut-short",
        ),
        pytest.param(
            {"unit": "Percent"}, None, {"basis": ["2018", "2020"]}, {}, id="share-no-derivation"
        ),
        pytest.param(
            {"unit": "USD"}, None, {"basis": ["2018", "2020"]}, {}, id="currency-no-derivation"
        ),
    ],
)
async def test_a_title_revise_of_a_share_headline_states_its_change_as_a_difference(
    unit: dict[str, Any],
    summary: dict[str, Any] | None,
    change: dict[str, Any],
    patch: dict[str, Any],
) -> None:
    """A title revise reads no frame, so it judges a stored percent change by the unit
    the stored select names, else by the one series the stored card's `fact_summary`
    lists: on a share it writes the difference with the title, the basis kept. A
    summary of several series, or one cut short, leaves the change as stored, and a
    change naming no derivation, which reads as a difference, is never patched."""
    stored = {
        "type": "stat_card",
        "frame_ref": DEU,
        "select": {"financingProvider": "country/KEN", **unit},
        "window": _YEARS,
        "change": change,
        "title": "Kenya",
    }
    executor = _Answers(
        describe_component=[_described("cmp_1", stored, fact_summary=summary)],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "title": "Kenya's ODA"}, executor
    )

    assert result.ok, result.refusal
    assert executor.tools() == ["describe_component", "write_component"]
    assert _write_of(executor)["intent"] == {"title": "Kenya's ODA", **patch}


@pytest.mark.parametrize(
    ("sent", "patched"),
    [
        pytest.param({"end": "2022"}, {"end": "2022"}, id="new-window"),
        pytest.param({}, None, id="every-period"),
    ],
)
async def test_a_window_revise_sends_the_whole_new_window(
    sent: dict[str, Any], patched: dict[str, Any] | None
) -> None:
    """A window {2015, 2020} revised with {end: 2022} draws from the frame's first
    period, as a create with that window would: the patch carries the new window whole,
    which the platform puts in place of the stored one. A window of `{}` clears it: the
    patch sets it null, which the platform reads as clearing it."""
    stored = {**_TREND, "window": {"start": "2015", "end": "2020"}}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[_view(_MEMBERS[:5], coverage=["2010", "2022"])],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {
            "component_id": "cmp_1",
            "write_token": "cmw_1",
            "window": sent,
            "show": _MEMBERS[:5],
        },
        executor,
    )

    assert result.ok, result.refusal
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"] == {"window": patched}


async def test_a_compare_revise_sends_the_whole_new_select() -> None:
    """The platform puts each top-level field a patch names in place of the stored one,
    so a revise from compare financingProvider to recipient sends a select holding
    recipient alone, with no null for the dimension it leaves."""
    stored = {**_TREND, "select": {"financingProvider": _MEMBERS[:2]}}
    view = {
        "dimensions": [
            {"name": "financingProvider", "values": _MEMBERS[:2], "total_count": 2},
            {"name": "recipient", "values": ["country/KEN", "country/UGA"], "total_count": 2},
        ],
        "coverage": ["2015", "2022"],
        "series_count": 2,
    }
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[
            ToolResult(
                content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
            )
        ],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "compare": "recipient"}, executor
    )

    assert result.ok, result.refusal
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"]["select"] == {"recipient": ["country/KEN", "country/UGA"]}


async def test_a_show_that_repeats_a_value_selects_what_is_stored() -> None:
    """The platform stores a select's list sorted with its repeats dropped, so a show
    naming a stored value twice selects what is stored, and the revise sends no select."""
    executor = _Answers(
        describe_component=[_described("cmp_1", _TREND)],
        describe_frame=[_view(_MEMBERS[:5], coverage=["2015", "2022"])],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {
            "component_id": "cmp_1",
            "write_token": "cmw_1",
            "title": "x",
            "show": [*_MEMBERS[:5], _MEMBERS[0]],
        },
        executor,
    )

    assert result.ok, result.refusal
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"] == {"title": "x"}


async def test_a_headline_revise_of_show_alone_keeps_its_compare(held: Hold) -> None:
    """A headline selects one value of its compare, so the stored compare is read from
    that value, and a revise naming only show patches the value: the window and change
    it works out again are the ones stored."""
    await held(DEU, _growing(_MEMBERS[:5], _years(2015, 2022)))
    stored = {
        "type": "stat_card",
        "frame_ref": DEU,
        "select": {"financingProvider": _MEMBERS[0]},
        "window": {"start": "2021", "end": "2022"},
        "change": {"basis": ["2021", "2022"], "derivation": "percent_change"},
    }
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[_view(_MEMBERS[:5], coverage=["2015", "2022"])],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "show": [_MEMBERS[1]]}, executor
    )

    assert result.ok, result.text
    assert _write_of(executor)["intent"] == {"select": {"financingProvider": _MEMBERS[1]}}


async def test_a_headline_revise_over_unread_rows_keeps_its_stored_change() -> None:
    """A headline revise that keeps its member and window, over a frame whose rows
    cannot be read just now, cannot check the change again. The change stays as
    stored, since the platform checked it when it was written: the patch leaves it out
    in place of clearing it."""
    stored = {
        "type": "stat_card",
        "frame_ref": DEU,
        "select": {"financingProvider": _MEMBERS[0]},
        "window": {"start": "2021", "end": "2022"},
        "change": {"basis": ["2021", "2022"], "derivation": "percent_change"},
        "title": "Aid",
    }
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[_view(_MEMBERS[:5], coverage=["2015", "2022"])],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {
            "component_id": "cmp_1",
            "write_token": "cmw_1",
            "title": "Aid from one donor",
            "window": {"start": "2021", "end": "2022"},
        },
        executor,
    )

    assert result.ok, result.text
    assert _write_of(executor)["intent"] == {"title": "Aid from one donor"}


@pytest.mark.parametrize(
    ("offset", "quoted", "fixed"),
    [
        ("x", '"x"', "x"),
        (None, "null", None),
        (1.5, "1.5", 1.5),
        (True, "true", True),
        ([1, 2], "[1, 2]", [1, 2]),
        # A quote inside the offset is escaped, so it cannot close the quotation.
        ('a"b', '"a\\"b"', 'a\\"b'),
        ("y" * 400, f'"{"y" * 200}...(truncated)"', f"{'y' * 200}...(truncated)"),
        (
            list(range(400)),
            f"{json.dumps(list(range(400)))[:200]}...(truncated)",
            f"{json.dumps(list(range(400)))[:200]}...(truncated)",
        ),
    ],
)
async def test_a_window_offset_that_is_no_whole_number_is_refused(
    offset: Any, quoted: str, fixed: Any
) -> None:
    """The refusal quotes the offset as the caller sent it, in JSON's terms and capped,
    and `fix.offset` holds the offset as the message states it."""
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:1], coverage=["2015", "2022"])],
        write_component=[_WROTE],
    )
    window = {"start": {"anchor": "latest", "offset": offset}, "end": LATEST}

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "headline", "compare": "financingProvider", "window": window},
        executor,
    )

    assert result.code == "window_invalid"
    refusal = result.refusal or {}
    assert refusal["fix"] == {"argument": "window", "offset": fixed}
    assert f"latest; {quoted} is not one." in refusal["message"]
    assert len(refusal["message"]) < 400
    assert "write_component" not in executor.tools()


async def test_a_revise_without_its_write_token_is_refused_before_any_call() -> None:
    replay = _Replay()

    result = await run_chart({"component_id": "cmp_1", "title": "x"}, replay)

    assert result.code == "write_token_missing"
    assert replay.calls == []


# ----------------------------------------------------------------------------
# A chart step


@pytest.fixture
async def catalogue() -> Catalogue:
    return await read_catalogue(CHILDREN, shape=public_tool)


async def test_a_chart_step_lists_no_write_in_its_expansion(catalogue: Catalogue) -> None:
    """A step's `expansion` names the analysis verbs it ran; a chart's write is none."""
    plan = {
        "steps": [
            {
                "id": "c",
                "op": "chart",
                "args": {"frame_ref": DEU, "recipe": "trend", "title": "Germany's ODA to Kenya"},
            }
        ]
    }

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"chart": chart_handler()},
        executor=_Replay(),
    )

    assert result.is_error is False
    assert (result.meta or {})[STEPS_META_KEY] == [
        {
            "id": "c",
            "op": "chart",
            "state": "ok",
            "code": None,
            "expansion": [],
            "handle": {"component_id": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1", "revision": 1},
        }
    ]
    assert "write_token=cmw_Su0XPAJuAnbLHSi2OA4haA" in result.content[0].text


_CHANGE_LEFT_OUT = {
    "kind": "change_left_out",
    "periods": ["2020"],
    "reason": "basis_unobserved",
    "text": "The change from 2015 to 2020 is left out: 2020 has no value.",
}


@pytest.mark.parametrize(
    ("caveat", "sentence"),
    [
        (None, "Values of infectious disease control in 2024 are provisional."),
        (_CHANGE_LEFT_OUT, _CHANGE_LEFT_OUT["text"]),
    ],
    ids=["provisional", "change-left-out"],
)
async def test_a_chart_step_the_plan_does_not_return_names_its_cards_caveats(
    catalogue: Catalogue, caveat: dict[str, Any] | None, sentence: str
) -> None:
    """A step the plan does not return keeps only its line, so that line names the
    sentence of each caveat the card's resolved revision states, a kind the relay has
    never seen (a stat card's `change_left_out`) included, and names the write token
    once."""
    replay = _Replay()
    key = _key("write_component", {"intent": DEU_TREND})
    recorded = replay.replies[key]
    envelope = json.loads(
        (
            Path(__file__).resolve().parents[4]
            / "presentation-mcp/tests/fixtures/resolved_revision/line_chart_description.json"
        ).read_text()
    )
    if caveat is not None:
        envelope["description"]["caveats"] = [caveat]
    replay.replies[key] = ToolResult(
        content=recorded.content,
        structured_content=recorded.structured_content,
        meta={**(recorded.meta or {}), RESOLVED_PAYLOAD_META_KEY: envelope},
    )

    async def kept(arguments: Mapping[str, Any], executor: Any) -> OpResult:
        return OpResult(op="filter", content=[TextContent(type="text", text="filter: kept.")])

    plan = {
        "steps": [
            {"id": "c", "op": "chart", "args": DEU_TREND_ARGS},
            {"id": "f", "op": "filter", "args": {"frame_ref": DEU, "predicates": []}},
        ],
        "return": ["f"],
    }

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"chart": chart_handler(), "filter": kept},
        executor=replay,
    )

    [line] = [ln for ln in result.content[0].text.splitlines() if ln.startswith("- c (chart):")]
    assert f"Caveats: {sentence}" in line
    assert line.count("cmw_") == 1


async def test_a_failed_plan_hands_back_a_finished_charts_component_in_completed(
    catalogue: Catalogue,
) -> None:
    """A host's model may read `structuredContent` alone, so a failed plan's `completed`
    maps a finished chart to its `component_id` and `write_token`, read from the fields
    presentation-mcp's reply carries them in, whatever a series label in its text says,
    and the chart's digest stays in the content."""
    replay = _Replay()
    token = "cmw_TheTokenTheRendererGot1"
    component = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
    decoy = "cmw_series"
    replay.replies[_key("write_component", {"intent": DEU_TREND})] = _write_result(
        {
            "component_id": component,
            "revision": 1,
            "fact_summary": {"series": [{"label": decoy}]},
        },
        write_token=token,
        lead=f"Line chart of {decoy}, write_token: {decoy}",
        view={"view": "shell"},
        meta=_RESOLVED,
    )

    async def refused(arguments: Mapping[str, Any], executor: Any) -> OpResult:
        return refused_op(
            "filter",
            code="frame_not_held",
            retry_mode=RetryMode.RETRY_AFTER_DELAY,
            message="Not held.",
            fix={},
        )

    plan = {
        "steps": [
            {"id": "c", "op": "chart", "args": DEU_TREND_ARGS},
            {"id": "g", "op": "filter", "args": {"frame_ref": DEU, "predicates": []}},
        ],
        "return": ["c"],
    }

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"chart": chart_handler(), "filter": refused},
        executor=replay,
    )

    text = result.content[0].text
    assert result.is_error is True
    envelope = result.structured_content or {}
    assert envelope["completed"] == {"c": {"component_id": component, "write_token": token}}
    # The one resent step's own mode is the top level's.
    assert (envelope["retry_mode"], envelope["fix"]) == ("retry_after_delay", {"resend": ["g"]})
    assert "[c]\n" in text


async def test_a_chart_step_refused_beside_an_ok_step_makes_the_plan_an_error(
    catalogue: Catalogue,
) -> None:
    """A chart step whose write is refused for a busy service makes the plan an error
    with the refusal's retry guidance, and names the step that finished, whose digest
    stays in the content, so a retry resends the chart alone."""
    replay = _Replay()
    replay.replies[_key("write_component", {"intent": DEU_TREND})] = refusal_result(
        RefusalEnvelope(
            code="service_unavailable",
            retry_mode=RetryMode.RETRY_AFTER_DELAY,
            message="Busy.",
            fix={},
            retry_after_s=3600.0,
        )
    )

    async def kept(arguments: Mapping[str, Any], executor: Any) -> OpResult:
        return OpResult(op="filter", content=[TextContent(type="text", text="filter: kept.")])

    plan = {
        "steps": [
            {"id": "f", "op": "filter", "args": {"frame_ref": DEU, "predicates": []}},
            {"id": "c", "op": "chart", "args": DEU_TREND_ARGS},
        ],
        "return": ["f", "c"],
    }

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"chart": chart_handler(), "filter": kept},
        executor=replay,
    )

    envelope = result.structured_content or {}
    assert result.is_error is True
    assert envelope["code"] == "service_unavailable"
    # A finished step makes resending the call whole wrong, so the top level names the
    # step to resend, with its own retry mode and delay.
    assert envelope["retry_mode"] == RetryMode.RETRY_AFTER_DELAY
    assert envelope["retry_after_s"] == 3600.0
    assert "Wait about 60 minutes first." in envelope["message"]
    assert envelope["fix"] == {"resend": ["c"]}
    assert envelope["completed"] == {"f": None}
    assert "[f]\nfilter: kept." in result.content[0].text


def _source(catalogue: Catalogue) -> Callable[[], Awaitable[Catalogue]]:
    async def source() -> Catalogue:
        return catalogue

    return source


async def test_a_chart_step_reads_show_from_an_earlier_step_or_as_listed(
    catalogue: Catalogue,
) -> None:
    """`show` names an earlier step's frame as `frame_ref` does, and a list of values
    passes as it is."""
    produced = OpResult(op="filter", content=[], frame_ref=TOP_FIVE)
    sent: list[Mapping[str, Any]] = []

    async def source(arguments: Mapping[str, Any], executor: Any) -> OpResult:
        return produced

    async def chart(arguments: Mapping[str, Any], executor: Any) -> OpResult:
        sent.append(arguments)
        return OpResult(op=CHART, content=[TextContent(type="text", text="chart: drawn.")])

    plan = {
        "steps": [
            {"id": "r", "op": "filter", "args": {"frame_ref": KEN_ALL, "predicates": []}},
            {"id": "a", "op": "chart", "args": {"frame_ref": KEN_ALL, "show": "r"}},
            {"id": "b", "op": "chart", "args": {"frame_ref": KEN_ALL, "show": ["country/DEU"]}},
        ]
    }

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"filter": source, CHART: chart},
        executor=_Replay(),
    )

    assert result.is_error is False, result.content[0].text
    assert [arguments["show"] for arguments in sent] == [TOP_FIVE, ["country/DEU"]]


async def test_a_chart_answers_with_the_view_write_component_draws(catalogue: Catalogue) -> None:
    """A chart's answer carries the write's `structuredContent` and `_meta`, and the
    public parent passes the view and the `_meta` keys a host reads, since `chart`
    declares write_component's view."""
    replay = _Replay()
    key = _key("write_component", {"intent": DEU_TREND})
    recorded = replay.replies[key]
    view_state = {**_RESOLVED, VIEW_STATE_META_KEY: {"revision": 1}}
    replay.replies[key] = ToolResult(
        content=recorded.content,
        structured_content=recorded.structured_content,
        meta={**(recorded.meta or {}), **view_state},
    )
    tool = ChartTool.build(executor=replay, catalogue=_source(catalogue))

    answered = shape_result(
        await tool.run({"frame_ref": DEU, "recipe": "trend", "title": "Germany's ODA to Kenya"}),
        tool=tool,
    )

    assert answered.is_error is False
    assert answered.structured_content == recorded.structured_content
    assert answered.meta == {
        VIEW_STATE_META_KEY: {"revision": 1},
        COMPONENT_META_KEY: (recorded.meta or {})[COMPONENT_META_KEY],
    }


# ----------------------------------------------------------------------------
# describe


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        return OpResult(op=tool, content=[TextContent(type="text", text=f"{tool} answer")])


@pytest.mark.parametrize(
    ("arguments", "call"),
    [
        ({"ref": "country/KEN"}, ("describe", {"ids": ["country/KEN"]})),
        (
            {"ref": ["country/KEN", "country/UGA"]},
            ("describe", {"ids": ["country/KEN", "country/UGA"]}),
        ),
        ({"ref": "skill:dfo"}, ("get_skill", {"skill_id": "dfo"})),
        (
            {"ref": "skill:dfo/references/core-oda.md"},
            ("get_skill", {"skill_id": "dfo", "path": "references/core-oda.md"}),
        ),
        ({"ref": "sources"}, ("sources", {})),
        (
            {"ref": "provenance/ONEDAC2aBilateral"},
            ("sources", {"ref": "provenance/ONEDAC2aBilateral"}),
        ),
        (
            {"ref": DEU["spec_id"], "dimension": "stat_var"},
            ("describe_frame", {"frame_ref": {"spec_id": DEU["spec_id"]}, "dimension": "stat_var"}),
        ),
        (
            {"ref": KEN_ALL["spec_id"], "query": "fund"},
            ("describe_frame", {"frame_ref": {"spec_id": KEN_ALL["spec_id"]}, "query": "fund"}),
        ),
        (
            {"ref": TOP_FIVE, "dimension": "donor"},
            ("describe_frame", {"frame_ref": TOP_FIVE, "dimension": "donor"}),
        ),
        (
            {"ref": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1", "revision": 1},
            (
                "describe_component",
                {"component_id": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1", "revision": 1},
            ),
        ),
    ],
)
async def test_describe_sends_each_prefix_to_the_tool_that_explains_it(
    arguments: dict[str, Any], call: tuple[str, dict[str, Any]], catalogue: Catalogue
) -> None:
    recorder = _Recorder()

    result = await describe_ref(arguments, catalogue=catalogue, executor=recorder)

    assert recorder.calls == [call]
    assert result.text == f"{call[0]} answer"


class _Catalogued:
    """An executor whose graph `describe` answers with `nodes` and whose `sources`
    answers with a listing, or with `sources_refusal`'s code."""

    def __init__(self, nodes: list[dict[str, Any]], sources_refusal: str | None = None) -> None:
        self.nodes = nodes
        self.sources_refusal = sources_refusal
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        if tool == "sources" and "ref" not in arguments:
            listing = "dc/d/x1\nundata/p/y2"
            return OpResult(op=tool, content=[TextContent(type="text", text=listing)])
        if tool == "sources" and self.sources_refusal is not None:
            child = ChildRefusal(
                tool=tool,
                code=self.sources_refusal,
                retry_mode=RetryMode.DO_NOT_RETRY,
                retry_after_s=None,
                upstream_code=None,
                data={},
                argument=None,
            )
            return OpResult(op=tool, content=[], child=child)
        if tool == "sources":
            return OpResult(op=tool, content=[TextContent(type="text", text="documentation")])
        return OpResult(
            op=tool,
            content=[TextContent(type="text", text="card")],
            structured_content={"nodes": self.nodes},
        )


@pytest.mark.parametrize(("ref", "kind"), [("dc/d/x1", "dataset"), ("undata/p/y2", "provenance")])
async def test_describe_of_a_listed_dataset_ref_returns_its_documentation(
    ref: str, kind: str, catalogue: Catalogue
) -> None:
    executor = _Catalogued([{"id": ref, "kind": kind}])

    listing = await describe_ref({"ref": "sources"}, catalogue=catalogue, executor=executor)
    listed = listing.text.splitlines()[["dc/d/x1", "undata/p/y2"].index(ref)]
    result = await describe_ref({"ref": listed}, catalogue=catalogue, executor=executor)

    assert result.text == "documentation"
    assert executor.calls[1:] == [("describe", {"ids": [ref]}), ("sources", {"ref": ref})]


@pytest.mark.parametrize(
    ("ref", "nodes", "refusal", "calls"),
    [
        pytest.param("dc/Count_Person", [{"kind": "statvar"}], None, ["describe"], id="other-kind"),
        pytest.param(
            "dc/d/x1", [{"kind": "dataset"}], "node_not_held", ["describe", "sources"], id="refused"
        ),
        pytest.param(
            ["dc/d/x1", "dc/d/x2"],
            [{"kind": "dataset"}],
            None,
            ["describe"],
            id="list",
        ),
    ],
)
async def test_describe_keeps_the_graph_answer_unless_sources_documents_the_node(
    ref: Any,
    nodes: list[dict[str, Any]],
    refusal: str | None,
    calls: list[str],
    catalogue: Catalogue,
) -> None:
    executor = _Catalogued(nodes, sources_refusal=refusal)

    result = await describe_ref({"ref": ref}, catalogue=catalogue, executor=executor)

    assert result.text == "card"
    assert [tool for tool, _ in executor.calls] == calls


@pytest.mark.parametrize("op", ["top_n", "chart", "rank"])
async def test_describe_op_gives_the_catalogue_signature_and_schema(
    op: str, catalogue: Catalogue
) -> None:
    recorder = _Recorder()

    result = await describe_ref({"ref": f"op:{op}"}, catalogue=catalogue, executor=recorder)

    assert recorder.calls == []
    signature, schema = result.text.split(f"\n\nFull input schema for {op}:\n")
    assert signature == catalogue.signature(op)
    assert json.loads(schema) == catalogue.op_schema(op)


async def test_describe_of_an_unknown_op_names_every_op(catalogue: Catalogue) -> None:
    result = await describe_ref({"ref": "op:pivot"}, catalogue=catalogue, executor=_Recorder())

    assert result.code == "op_unknown"
    assert (result.refusal or {})["fix"]["ops"] == list(catalogue.ops)


@pytest.mark.parametrize(
    ("tool", "arguments", "field"),
    [
        pytest.param("chart", {"frame_ref": DEU, "recipe": "pie"}, "recipe", id="chart-value"),
        pytest.param(
            "chart",
            {"frame_ref": DEU, "recipe": "trend", "recpie": "trend"},  # codespell:ignore recpie
            "recpie",  # codespell:ignore recpie
            id="chart-unexpected",
        ),
        pytest.param("describe", {"ref": 5}, "ref", id="describe-value"),
        pytest.param(
            "describe",
            {"ref": "op:top_n", "revison": 1},  # codespell:ignore revison
            "revison",  # codespell:ignore revison
            id="describe-unexpected",
        ),
    ],
)
async def test_chart_and_describe_name_each_argument_problem_by_its_field_alone(
    catalogue: Catalogue, tool: str, arguments: dict[str, Any], field: str
) -> None:
    """A tool's own argument problems name the argument as the caller sent it, an
    unexpected one included, with no step and no code beside the refusal's one
    `request_invalid`."""
    built = (
        ChartTool.build(executor=_Recorder(), catalogue=_source(catalogue))
        if tool == "chart"
        else DescribeTool.build(catalogue=_source(catalogue), executor=_Recorder())
    )

    result = await built.run(arguments)

    envelope = envelope_of(result)
    assert envelope["code"] == "request_invalid"
    problems = envelope["fix"]["problems"]
    assert field in [problem["field"] for problem in problems], problems
    assert all(set(problem) == {"field", "say"} for problem in problems), problems


_LONG = "x" * 5000


@pytest.mark.parametrize(
    "ref",
    [f"cmp_{_LONG}!", f"ops_{_LONG}", f"spec_{_LONG}!", f"op:{_LONG}"],
    ids=["component", "derived", "spec", "op"],
)
async def test_describe_echoes_a_long_reference_capped(catalogue: Catalogue, ref: str) -> None:
    result = await describe_ref({"ref": ref}, catalogue=catalogue, executor=_Recorder())

    message = (result.refusal or {})["message"]
    assert result.code is not None
    assert "...(truncated)" in message
    assert len(message) < 2 * MAX_LABEL_CHARS + len(", ".join(catalogue.ops)) + 200


async def test_mcp_serves_its_own_describe_and_chart() -> None:
    """`/mcp` answers `describe` itself, in place of data-mcp's, and checks a chart's
    arguments against the recipe schema before any child call."""
    parent = build_combined_mcp(settings=Settings(mcp_api_token=TOKEN))

    async with Client(parent) as client:
        listed: Callable[[str], Any] = {t.name: t for t in await client.list_tools()}.get
        described = await client.call_tool("describe", {"ref": "op:top_n"}, raise_on_error=False)
        charted = await client.call_tool("chart", {"recipe": "pie"}, raise_on_error=False)

    assert list(listed("describe").input_schema["properties"]) == [
        "ref",
        "dimension",
        "query",
        "revision",
    ]
    assert listed("chart").meta["ui"] == app_meta()["ui"]
    assert app_meta()["ui"]["resourceUri"].startswith("ui://")
    assert listed("describe").input_schema == DESCRIBE_SCHEMA
    assert described.is_error is False
    assert described.content[0].text.startswith("top_n(")
    assert charted.is_error is True
    assert envelope_of(charted)["code"] == "request_invalid"


# ----------------------------------------------------------------------------
# A frame whose period follows the latest data


class _Rolling:
    """An executor over a rolling growth frame of three reporters: `describe_frame` lists
    them, each read rebuilding the frame as the public profile does for a lost one when
    `lost` is set (counted in `rebuilds`), refusing `frame_unavailable` when `holds` is
    false; a write succeeds."""

    def __init__(
        self,
        *,
        lost: bool = False,
        holds: bool = True,
        stored: Mapping[str, Any] | None = None,
        written: ToolResult | None = None,
        view_delay: float = 0.0,
    ) -> None:
        self.lost, self.holds, self.stored, self.written = lost, holds, stored, written
        self.view_delay = view_delay
        self.rebuilds = 0
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        if tool == "write_component":
            return op_result(
                tool,
                self.written
                or _written("cmp_01M8EA9K7RHSEMB9KP4AMG1RE1", "cmw_Su0XPAJuAnbLHSi2OA4haA"),
            )
        if tool == "describe_component":
            assert self.stored is not None
            return op_result(tool, _described(arguments["component_id"], self.stored))
        assert tool == "describe_frame", tool
        await asyncio.sleep(self.view_delay)
        if self.lost:
            self.rebuilds += 1
            if not self.holds:
                lost = refusal_result(
                    RefusalEnvelope(
                        code="frame_unavailable",
                        retry_mode=RetryMode.DO_NOT_RETRY,
                        message="lost",
                        fix={},
                    )
                )
                return op_result(tool, lost)
        view = {
            "dimensions": [
                {"name": "stat_var", "values": [STAT_VAR], "total_count": 1},
                {"name": "reporter", "values": list(REPORTERS), "total_count": 3},
            ],
            "coverage": ["2019", "2022"],
            "series_count": 3,
        }
        return op_result(
            tool,
            ToolResult(
                content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
            ),
        )

    def sent(self, tool: str) -> list[dict[str, Any]]:
        return [arguments for name, arguments in self.calls if name == tool]


@pytest.fixture
async def rolling_scene(runner: Any) -> AsyncIterator[Scene]:
    async with one_reporter_ahead(runner) as made:
        yield made


FRANCE = REPORTERS[0]
_FRANCE_ONLY = {"frame_ref": None, "recipe": "trend", "compare": "reporter", "show": [FRANCE]}


async def test_a_chart_of_a_frame_with_no_latest_period_yet_answers_rolling_replay_pending(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recipe read that tells whether a frame rolls failed in a way a retry may mend,
    so no card is written and the caller is told to repeat the call."""
    ref, _ = await rolling_scene.rolling()

    async def unread(frame: FrameRef) -> None:
        raise DerivedUnread(code="upstream_error", retryable=True, detail=frame.spec_id)

    monkeypatch.setattr(rolling_cards, "derived_recipe", unread)
    executor = _Rolling()

    result = await run_chart(
        {**_FRANCE_ONLY, "frame_ref": ref.model_dump()},
        executor,
        rolling=RollingCards(replay=None),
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
    arguments = {**_FRANCE_ONLY, "frame_ref": ref.model_dump()}
    cards = RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE)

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


async def test_a_chart_of_a_rolling_frame_draws_the_frame_studios_card_draws(
    rolling_scene: Scene,
) -> None:
    """A card of one reporter on a frame counted over three is written on the frame
    replayed for that reporter, as Studio's write of the same intent is, and the replay
    runs for `/mcp`'s surface."""
    ref, _ = await rolling_scene.rolling()
    public_replays = Replays(rolling_scene)
    executor = _Rolling()

    result = await run_chart(
        {**_FRANCE_ONLY, "frame_ref": ref.model_dump()},
        executor,
        rolling=RollingCards(replay=public_replays, surface=MCP_SURFACE),
    )

    assert result.ok, result.text
    [write] = executor.sent("write_component")
    drawn = write["intent"]["frame_ref"]
    assert drawn != ref.model_dump()
    studio = await _studio_card(rolling_scene, {**write["intent"], "frame_ref": ref.model_dump()})
    assert drawn == studio["frame_ref"]
    assert public_replays.surfaces == [MCP_SURFACE]


async def _studio_card(scene: Scene, intent: dict[str, Any]) -> dict[str, Any]:
    """The intent `McpExecutor` sends for a write of `intent`: Studio's admission."""
    platform = Platform()
    admitted = await RollingCards(replay=Replays(scene)).admit(
        {"intent": intent},
        read_view=platform.view,
        read_stored=platform.stored,
    )
    return admitted.args["intent"]


async def test_a_revise_of_a_rolling_card_cannot_name_its_period_in_the_title(
    rolling_scene: Scene,
) -> None:
    """A title patch is judged as Studio's revise of the same card is: against the
    stored card on the rolling frame, through the `describe_component` the revise read."""
    ref, recipe = await rolling_scene.rolling()
    period = recipe["anchor"]["period"]
    stored = {
        "type": "line_chart",
        "frame_ref": ref.model_dump(),
        "select": {"stat_var": STAT_VAR, "reporter": [FRANCE]},
        "title": "Growth in France",
    }
    handle = {
        "component_id": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1",
        "write_token": "cmw_Su0XPAJuAnbLHSi2OA4haA",
    }

    async def revise(title: str) -> tuple[OpResult, _Rolling]:
        executor = _Rolling(stored=stored)
        result = await run_chart(
            {**handle, "title": title}, executor, rolling=RollingCards(replay=None)
        )
        return result, executor

    refused, executor = await revise(f"Growth in France to {period}")
    assert refused.refusal is not None
    assert refused.refusal["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    assert refused.refusal["retry_mode"] == RetryMode.CORRECT_AND_RETRY
    assert refused.refusal["fix"]["period"] == period
    assert refused.refusal["fix"]["argument"] == "title"
    assert executor.sent("write_component") == []
    # The stored intent was read once, by the revise, and the rules reused that read.
    assert len(executor.sent("describe_component")) == 1

    written, executor = await revise("France growth over three years")
    assert written.ok, written.text
    assert [w["intent"] for w in executor.sent("write_component")] == [
        {"title": "France growth over three years"}
    ]


_CLOSED = {"kind": "range", "start_year": 2010, "end_year": 2020}
_STORED_HANDLE = {
    "component_id": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1",
    "write_token": "cmw_Su0XPAJuAnbLHSi2OA4haA",
}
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
                rolling=RollingCards(replay=None),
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


def _codes_admit_can_raise() -> set[HarnessCode]:
    """Every `HarnessCode` `harness.cards.rolling.cards` names: each refusal it builds."""
    tree = ast.parse(Path(rolling_cards.__file__).read_text())
    return {
        HarnessCode[node.attr]
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "HarnessCode"
    }


def test_every_code_admit_can_raise_has_a_public_row_and_a_retry_mode() -> None:
    """A code `RollingCards.admit` raises that `/mcp` has no row for would answer the
    generic message, so a new code fails here until its row and retry mode are written."""
    assert _codes_admit_can_raise() == set(readers._WITHHELD_RETRY)
    for code, retry in readers._WITHHELD_RETRY.items():
        refusal = rolling_cards.CardWithheld(
            harness_refusal(code=code, message="in Studio's words")
        )

        answer = public_refusal(readers.withheld(refusal), name=CHART)

        assert answer.refusal is not None
        assert answer.refusal["code"] == code
        assert answer.refusal["retry_mode"] == retry
        assert answer.refusal["message"] != UNMAPPED.replace("{name}", CHART)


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

    store = SimpleNamespace(get_mint_record=get_mint_record)
    monkeypatch.setattr(holder, "get_store", lambda: store)
    monkeypatch.setattr(holder, "named_record", not_named)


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
        rolling=RollingCards(replay=None),
    )

    [write] = executor.sent("write_component")
    assert write["intent"]["change"]["basis"] == [{"anchor": "latest", "offset": -1}, LATEST]
    if refused:
        assert result.refusal is not None
        assert result.refusal["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
        assert result.refusal["fix"]["argument"] == "title"
    else:
        assert result.ok, result.text


class _Gated:
    """A replay that waits for `gate`, then runs `inner`, counting its starts."""

    def __init__(self, inner: Replays) -> None:
        self.inner = inner
        self.gate = asyncio.Event()
        self.started = 0

    async def __call__(self, recipe: Any, **kwargs: Any) -> Any:
        self.started += 1
        await self.gate.wait()
        return await self.inner(recipe, **kwargs)


async def _settled(cards: RollingCards) -> None:
    """Wait for the work `cards` has in flight to end."""
    async with asyncio.timeout(5):
        await asyncio.gather(*[*cards._running.values(), *cards._reading.values()])


async def test_a_replay_a_caller_stopped_waiting_on_runs_on_and_draws_the_next_call(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The replay runs on its own deadline, not the caller's. A caller whose time runs out
    answers `rolling_replay_pending` to repeat after `CALLER_WAIT_RETRY_S` and holds
    nothing, so the next call finds the frame the replay kept and draws it."""
    monkeypatch.setattr(rolling_cards, "MIN_CALLER_WAIT_S", 0.0)
    monkeypatch.setattr(chart, "WRITE_RESERVE_S", 0.0)
    monkeypatch.setattr(readers, "WRITE_RESERVE_S", 0.0)
    ref, _ = await rolling_scene.rolling()
    replay = _Gated(Replays(rolling_scene))
    cards = RollingCards(replay=replay, surface=MCP_SURFACE)
    arguments = {**_FRANCE_ONLY, "frame_ref": ref.model_dump()}

    async with asyncio.timeout(10):
        with use_call_deadline(CallDeadline.after(0.2)):
            first = await run_chart(arguments, _Rolling(), rolling=cards)
        replay.gate.set()
        await _settled(cards)
        executor = _Rolling()
        later = await run_chart(arguments, executor, rolling=cards)

    assert first.refusal is not None
    assert first.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert first.refusal["retry_after_s"] == rolling_cards.CALLER_WAIT_RETRY_S
    assert later.ok, later.text
    assert replay.started == 1
    [write] = executor.sent("write_component")
    assert write["intent"]["frame_ref"] != ref.model_dump()


async def test_a_caller_with_no_time_left_starts_no_work_and_holds_nothing_against_the_next(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller with under `MIN_CALLER_WAIT_S` left answers pending before any read or
    replay starts, and no hold is kept against the frame's series, so a caller with time
    draws the card."""
    monkeypatch.setattr(chart, "WRITE_RESERVE_S", 0.0)
    monkeypatch.setattr(readers, "WRITE_RESERVE_S", 0.0)
    ref, _ = await rolling_scene.rolling()
    replay = _Gated(Replays(rolling_scene))
    replay.gate.set()
    cards = RollingCards(replay=replay, surface=MCP_SURFACE)
    arguments = {**_FRANCE_ONLY, "frame_ref": ref.model_dump()}

    async with asyncio.timeout(10):
        with use_call_deadline(CallDeadline.after(rolling_cards.MIN_CALLER_WAIT_S / 4)):
            spent = await run_chart(arguments, _Rolling(), rolling=cards)
        assert replay.started == 0
        fresh = await run_chart(arguments, _Rolling(), rolling=cards)

    assert spent.refusal is not None
    assert spent.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert spent.refusal["retry_after_s"] == rolling_cards.CALLER_WAIT_RETRY_S
    assert fresh.ok, fresh.text
    assert replay.started == 1


_RELATIVE = {"start": {"anchor": "latest", "offset": -3}, "end": LATEST}


@pytest.mark.parametrize(
    ("stored_window", "arguments", "read"),
    [
        pytest.param(_RELATIVE, {"title": "A"}, False, id="title-only-no-digits"),
        pytest.param(_RELATIVE, {"title": "A 2024"}, True, id="title-with-digits"),
        pytest.param(None, {"window": _RELATIVE}, True, id="patch-states-one"),
        pytest.param(None, {"title": "A"}, False, id="neither-states-one"),
    ],
)
async def test_a_window_is_read_only_where_the_closed_window_rule_judges_the_write(
    monkeypatch: pytest.MonkeyPatch,
    stored_window: dict[str, Any] | None,
    arguments: dict[str, Any],
    read: bool,
) -> None:
    """The window is read only where `_refuse_closed_window` runs, on both surfaces:
    a title patch with no digits moves no period and reads none, however the stored card
    reads."""
    asked: list[str] = []

    async def mint_record(spec_id: str, content_version: str, *, logger: Any) -> Any:
        del content_version, logger
        asked.append(spec_id)
        return _record({"window": _CLOSED})

    _patch_mint(monkeypatch, mint_record)
    stored: dict[str, Any] = {"type": "line_chart", "frame_ref": DEU, "select": {}}
    if stored_window is not None:
        stored["window"] = stored_window

    with lookups_for_call():
        await run_chart(
            {**_STORED_HANDLE, **arguments},
            _Rolling(stored=stored),
            rolling=RollingCards(replay=None),
        )

    assert set(asked) == ({DEU["spec_id"]} if read else set())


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
    cards = RollingCards(replay=None)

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
    cards = RollingCards(replay=None)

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
    monkeypatch.setattr(holder, "named_record", gone)

    with pytest.raises(WindowUnread) as unread:
        await RollingCards(replay=None).window(DEU)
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
    cards = RollingCards(replay=None)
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

    refused = await run_chart(arguments, executor, rolling=RollingCards(replay=None))

    assert refused.refusal is not None
    assert refused.refusal["code"] == "service_unavailable"
    assert refused.refusal["retry_mode"] == RetryMode.RETRY_AFTER_DELAY
    assert executor.sent("write_component") == []

    _patch_mint(monkeypatch, _no_mint_record)
    try:
        set_definition_store(_Definitions({}))
        drawn = await run_chart(arguments, executor, rolling=RollingCards(replay=None))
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
        refused = await run_chart(arguments, _Rolling(), rolling=RollingCards(replay=None))
        set_definition_store(_Definitions({"requested_window": _OPEN}))
        drawn = await run_chart(arguments, _Rolling(), rolling=RollingCards(replay=None))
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
                {"frame_ref": DEU, **_RELATIVE_TREND}, executor, rolling=RollingCards(replay=None)
            )
        drawn = await run_chart(
            {"frame_ref": DEU, **_FIXED_TREND}, executor, rolling=RollingCards(replay=None)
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
    cards = RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE)

    result = await run_chart(
        {**_FRANCE_ONLY, "frame_ref": ref.model_dump(), "window": _RELATIVE},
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
            rolling=RollingCards(replay=None),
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


@pytest.mark.parametrize("revise", [False, True], ids=["create", "revise"])
async def test_a_title_naming_the_latest_period_of_a_bar_is_refused_with_the_stored_handle(
    monkeypatch: pytest.MonkeyPatch, revise: bool
) -> None:
    """A bar at the latest period states no window in the fact summary; its axis draws the
    period, which Studio reads as the title check's window too. `/mcp` refuses a title that
    names it after the write, and returns the handle of the card now stored, the
    `write_token` of a create included, so the caller can patch the title."""
    _patch_mint(monkeypatch, _open_mint_record)
    title = "Exports in 2024"
    stored = {
        "type": "line_chart",
        "frame_ref": DEU,
        "select": {"stat_var": STAT_VAR, "reporter": [FRANCE]},
        "title": "Exports",
    }
    executor = _Rolling(stored=stored, written=_stored_bar_write(title, period="2024"))
    arguments: dict[str, Any] = {**_FRANCE_ONLY, "frame_ref": DEU, "window": _RELATIVE}
    if revise:
        arguments = {**_STORED_HANDLE, "window": _RELATIVE, "title": title}
    else:
        arguments["title"] = title

    result = await run_chart(arguments, executor, rolling=RollingCards(replay=None))

    assert len(executor.sent("write_component")) == 1
    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    assert result.refusal["fix"]["period"] == "2024"
    assert result.refusal["fix"]["argument"] == "title"
    assert result.refusal["fix"]["component_id"] == _STORED_HANDLE["component_id"]
    assert result.refusal["fix"].get("write_token") == _STORED_HANDLE["write_token"]


async def test_a_reply_naming_only_the_component_leaves_the_write_token_to_the_revise_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The handle a post-write refusal returns is filled key by key: the reply's, else the
    call's own, so a reply that names the component and no token still gives both."""
    _patch_mint(monkeypatch, _open_mint_record)
    title = "Exports in 2024"
    bar = _stored_bar_write(title, period="2024")
    meta = dict(bar.meta or {})
    meta[COMPONENT_REPLY_META_KEY] = {
        key: value for key, value in meta[COMPONENT_REPLY_META_KEY].items() if key != "write_token"
    }
    reply = ToolResult(content=bar.content, meta=meta)
    stored = {
        "type": "line_chart",
        "frame_ref": DEU,
        "select": {"stat_var": STAT_VAR, "reporter": [FRANCE]},
        "title": "Exports",
    }

    result = await run_chart(
        {**_STORED_HANDLE, "window": _RELATIVE, "title": title},
        _Rolling(stored=stored, written=reply),
        rolling=RollingCards(replay=None),
    )

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.TITLE_QUOTES_ROLLING_PERIOD
    assert result.refusal["fix"]["component_id"] == _STORED_HANDLE["component_id"]
    assert result.refusal["fix"]["write_token"] == _STORED_HANDLE["write_token"]


async def test_the_reads_a_chart_makes_before_its_write_count_against_the_write_reserve(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The call's deadline starts when the chart starts. A slow `describe_frame` before the
    write and a slow recipe read inside the rules leave the replay the rest of the call
    less the write's reserve, so the chart answers before `deadline - reserve`, not
    after it."""
    monkeypatch.setattr(chart, "WRITE_RESERVE_S", 0.4)
    monkeypatch.setattr(readers, "WRITE_RESERVE_S", 0.4)
    monkeypatch.setattr(rolling_cards, "MIN_CALLER_WAIT_S", 0.0)
    ref, _ = await rolling_scene.rolling()
    real = rolling_cards.derived_recipe

    async def slow_recipe(frame: FrameRef) -> Any:
        await asyncio.sleep(0.3)
        return await real(frame)

    monkeypatch.setattr(rolling_cards, "derived_recipe", slow_recipe)
    replay = _Gated(Replays(rolling_scene))
    cards = RollingCards(replay=replay, surface=MCP_SURFACE)
    begun = time.monotonic()

    async with asyncio.timeout(5):
        result = await run_chart(
            {**_FRANCE_ONLY, "frame_ref": ref.model_dump()},
            _Rolling(view_delay=0.3),
            rolling=cards,
            deadline_s=1.0,
        )
    elapsed = time.monotonic() - begun
    replay.gate.set()
    await _settled(cards)

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert elapsed < 1.0 - 0.4 + 0.15


async def test_a_kept_frames_recipe_stays_with_it_while_other_frames_are_read(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recipe a window read needs is kept beside the frame's cached entry, so it is
    there for as long as the frame is, however many other frames are read."""
    monkeypatch.setattr(rolling_cards, "MAX_FRAMES_KEPT", 3)
    ref, recipe = await rolling_scene.fixed()

    async def recipe_of(frame: FrameRef) -> Any:
        del frame
        return recipe

    monkeypatch.setattr(rolling_cards, "_recipe_of", recipe_of)
    cards = RollingCards(replay=None)
    held = ref.model_dump()
    await cards.frame(held)
    for number in range(3):
        other = {"spec_id": f"ops_{number:032x}", "content_version": f"ocv_{number:032x}"}
        await cards.frame(other)
        await cards.frame(held)

    assert cards.fixed_recipe(held) == recipe


async def test_a_derived_frame_whose_recipe_is_not_held_refuses_to_repeat_and_is_not_drawn(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no recipe to read its window from, a card stating a relative period on a derived
    frame cannot be judged: `service_unavailable`, to repeat, not a card drawn unchecked."""
    ref, _ = await rolling_scene.fixed()
    monkeypatch.setattr(RollingCards, "fixed_recipe", lambda self, ref: None)
    executor = _Rolling()

    result = await run_chart(
        {**_FRANCE_ONLY, "frame_ref": ref.model_dump(), "window": _RELATIVE},
        executor,
        rolling=RollingCards(replay=None),
    )

    assert result.refusal is not None
    assert result.refusal["code"] == "service_unavailable"
    assert executor.sent("write_component") == []


async def test_a_caller_nearly_out_of_time_writes_a_card_whose_replay_is_kept(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The floor on a caller's time applies where a read or replay would start or be
    joined. A card whose frame the earlier call kept is written however little time its
    caller has left."""
    monkeypatch.setattr(chart, "WRITE_RESERVE_S", 0.0)
    monkeypatch.setattr(readers, "WRITE_RESERVE_S", 0.0)
    ref, _ = await rolling_scene.rolling()
    cards = RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE)
    arguments = {**_FRANCE_ONLY, "frame_ref": ref.model_dump()}
    first = await run_chart(arguments, _Rolling(), rolling=cards)
    assert first.ok, first.text

    with use_call_deadline(CallDeadline.after(rolling_cards.MIN_CALLER_WAIT_S / 4)):
        late = await run_chart(arguments, _Rolling(), rolling=cards)

    assert late.ok, late.text


async def test_the_chart_and_run_steps_run_under_the_call_limit_the_combined_server_is_built_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call that carries no deadline of its own gets the server's call limit less the
    margin `get_data` keeps, not the default limit, in `chart`, `run_steps` and the
    `chart` step's handler. With no card replay the server still builds `RollingCards`, so
    a card whose period follows the latest data refuses `rolling_replay_not_configured`
    where it would otherwise be drawn unchecked."""
    built: dict[str, dict[str, Any]] = {"chart": {}, "steps": {}, "handler": {}}

    def spied(name: str, original: Any) -> Any:
        def spy(*args: Any, **kwargs: Any) -> Any:
            built[name].update(kwargs)
            return original(*args, **kwargs)

        return spy

    chart_build = ChartTool.build.__func__  # type: ignore[attr-defined]
    steps_build = RunStepsTool.build.__func__  # type: ignore[attr-defined]
    monkeypatch.setattr(ChartTool, "build", classmethod(spied("chart", chart_build)))
    monkeypatch.setattr(
        RunStepsTool,
        "build",
        classmethod(spied("steps", steps_build)),
    )
    monkeypatch.setattr(combined_mcp, "chart_handler", spied("handler", combined_mcp.chart_handler))

    # The server builds `chart` when it starts.
    async with Client(
        build_combined_mcp(settings=Settings(mcp_api_token=TOKEN), call_limit_s=20.0)
    ):
        pass

    expected = external_deadline_s(20.0)
    assert expected == 17.0
    assert [built[name]["deadline_s"] for name in ("chart", "steps", "handler")] == [expected] * 3
    rolling = built["chart"]["rolling"]
    assert isinstance(rolling, RollingCards)


async def test_the_external_call_budget_ends_its_deadline_before_the_servers_call_limit() -> None:
    """`get_data`'s budget and the chart's default deadline follow one function of the
    server's call limit (`external_deadline_s`)."""
    seen: list[float | None] = []

    async def call_next(_: Any) -> str:
        seen.append(current_call_budget().deadline_s)
        return "done"

    limit_s = 60.0
    middleware = ExternalCallBudget(deadline_s=external_deadline_s(limit_s))

    await middleware.on_call_tool(SimpleNamespace(), call_next)  # type: ignore[arg-type]

    assert seen == [external_deadline_s(limit_s)] == [57.0]


@pytest.mark.parametrize(
    ("unread", "code", "retry"),
    [
        ("recipe_not_found", "recipe_not_found", RetryMode.CORRECT_AND_RETRY),
        ("artifact_expired", "artifact_expired", RetryMode.CORRECT_AND_RETRY),
        ("recipe_frozen", "recipe_frozen", RetryMode.CORRECT_AND_RETRY),
        ("upstream_error", "service_unavailable", RetryMode.RETRY_AFTER_DELAY),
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

    monkeypatch.setattr(rolling_cards, "derived_recipe", unserved)

    with caplog.at_level(logging.ERROR, logger=chart.logger.name):
        result = await run_chart(
            {**_FRANCE_ONLY, "frame_ref": ref.model_dump(), "window": _RELATIVE},
            _Rolling(),
            rolling=RollingCards(replay=None),
        )

    assert result.refusal is not None
    assert result.refusal["code"] == code
    assert result.refusal["retry_mode"] == retry
    assert (code == "internal_error") is any(
        r.levelno == logging.ERROR and unread in r.getMessage() for r in caplog.records
    )


@pytest.mark.parametrize("coverage", [["2022", "2022"], ["2022-12", "2022-12"]])
async def test_a_compare_over_the_cap_on_a_frame_of_one_period_is_cut_at_that_period(
    held: Hold, coverage: list[str]
) -> None:
    """With one period there is nothing to pin among, so the cut is at that period and
    the trend states no window, which would name a period the frame may gain."""
    await held(DEU, _growing(_MEMBERS, coverage[:1]))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS, coverage=coverage)], write_component=[_WROTE]
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider"}, executor
    )

    assert result.ok, result.text
    assert f"with a value in {coverage[0]}." in result.text
    assert "window" not in _write_of(executor)["intent"]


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

    monkeypatch.setattr(rolling_cards, "derived_recipe", unheld)
    cards = RollingCards(replay=None)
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
                {"frame_ref": DEU, **_RELATIVE_TREND}, executor, rolling=RollingCards(replay=None)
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
    `show_over_cap` with no write, and draws it once `show` names the values."""
    admit(monkeypatch, dataclasses.replace(LIMITS, line_chart_series=2))
    _serve_derived(monkeypatch, "reporter", list(REPORTERS), STAT_VAR)
    ref, _ = await rolling_scene.rolling()
    cards = RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE)
    arguments = {"frame_ref": ref.model_dump(), "recipe": "trend", "compare": "reporter"}
    executor = _Rolling()

    refused = await run_chart(arguments, executor, rolling=cards)

    assert refused.refusal is not None
    assert refused.refusal["code"] == "show_over_cap"
    assert refused.refusal["fix"]["argument"] == "show"
    assert [tool for tool, _ in executor.calls if tool == "write_component"] == []

    named = await run_chart({**arguments, "show": [FRANCE]}, _Rolling(), rolling=cards)

    assert named.ok, named.text


async def test_a_title_revise_on_a_frame_with_an_unsettled_anchorless_recipe_is_judged(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recipe of the form dfo-apis' migration has not settled is read again on every
    call, and one that rolls with no anchor is refused. A revise of the title alone draws
    the stored card on the periods it holds, so it is judged on the window the recipe's
    root states, as one with a settled recipe is; with the recipe not kept for the refusal,
    its window read would refuse `service_unavailable` to repeat."""
    ref, recipe = await rolling_scene.rolling()

    async def unsettled(frame: FrameRef) -> Any:
        del frame
        return {**recipe, "anchor": None, "schema_version": 1}

    monkeypatch.setattr(rolling_cards, "derived_recipe", unsettled)
    stored = {
        "type": "stat_card",
        "frame_ref": ref.model_dump(),
        "title": "Aid against the year before",
        "change": {"basis": [{**LATEST, "offset": -1}, LATEST]},
    }

    async def record(spec_id: str, content_version: str, *, logger: Any) -> Any:
        del spec_id, content_version, logger
        return _record({})

    _patch_mint(monkeypatch, record)
    set_definition_store(_Definitions({"requested_window": _OPEN}))
    executor = _Rolling(stored=stored)
    try:
        result = await run_chart(
            {**_STORED_HANDLE, "title": "Aid in 2015 against 2010"},
            executor,
            rolling=RollingCards(replay=None),
        )
    finally:
        set_definition_store(None)

    assert result.ok, result.refusal
    assert len(executor.sent("write_component")) == 1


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
        patch.setattr(rolling_cards, "derived_recipe", unheld)
        _serve_derived(patch, "financingProvider", _MEMBERS, ODA)
        result = await run_chart(
            {"frame_ref": frame, "recipe": "trend"},
            executor,
            rolling=RollingCards(replay=None),
        )

    assert result.refusal is not None
    assert result.refusal["code"] == "show_over_cap"
    assert executor.tools() == ["describe_frame"]


async def test_a_revise_naming_the_frame_a_card_was_replayed_from_creates_a_new_component(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A card created on rolling frame F is stored on F', the frame its series were replayed
    to, and the component records no link back to F. A revise that names F therefore
    names another frame than the card's, creates a new component, and says so; the answer
    does not depend on which instance holds what a process remembered."""
    ref, _ = await rolling_scene.rolling()
    cards = RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE)
    created = _Rolling()
    first = await run_chart({**_FRANCE_ONLY, "frame_ref": ref.model_dump()}, created, rolling=cards)
    assert first.ok, first.text
    [written] = created.sent("write_component")
    replayed = written["intent"]["frame_ref"]
    assert replayed != ref.model_dump()
    stored = {
        "type": "line_chart",
        "frame_ref": replayed,
        "select": written["intent"]["select"],
        "title": "Before",
    }
    revised = _Rolling(stored=stored)

    result = await run_chart(
        {**_STORED_HANDLE, "frame_ref": ref.model_dump(), "title": "After"},
        revised,
        rolling=cards,
    )

    assert result.ok, result.text
    assert [write.get("component_id") for write in revised.sent("write_component")] == [None]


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

        monkeypatch.setattr(rolling_cards, "derived_recipe", unheld)
    if shape == "unread":

        async def unread(frame: FrameRef) -> None:
            raise DerivedUnread(code="artifact_expired", retryable=False, detail=frame.spec_id)

        monkeypatch.setattr(rolling_cards, "derived_recipe", unread)
    return ref.model_dump()


# The refusal each shape gives a card stating a relative period when no stored object
# states its window, by whether dfo-apis holds the definition (`apis`).
_PARITY_UNKNOWN = {
    "unheld": "recipe_not_found",
    "unread": "artifact_expired",
    "both_missing": "frame_unavailable",
    "integrity": "frame_integrity_failed",
}
# Shapes whose record states the window in its scope alone, with no definition stored.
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
        "select": {"stat_var": STAT_VAR, "reporter": [FRANCE]},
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

            monkeypatch.setattr(holder, "named_record", named)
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
        studio = McpExecutor(
            settings=Settings(), rolling_cards=RollingCards(replay=Replays(rolling_scene))
        )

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
        cards = RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE)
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


def _studio_cuts(total: int) -> bool:
    """Whether Studio's `decide` reads a frame's rows to cut a compare of `total` values
    over a frame that does not roll, with no periods counted from the latest data."""
    view = {
        "rolling": False,
        "dimensions": [
            {"name": "financingProvider", "values": [], "plural": True, "total_count": total}
        ],
    }
    request = ChartRequest(type="line_chart", select={})
    return _studio_reads_to_cut(request, view, rolls=False)


def _studio_reads_to_cut(request: ChartRequest, view: dict[str, Any], *, rolls: bool) -> bool:
    """Whether Studio's `decide`, on a frame whose view rolls as `rolls` says, reads the
    frame's rows to plan a cut of `request` (`PlacementQuery.cuts`)."""
    decided = _studio_decides(request, view, rolls=rolls)
    return isinstance(decided, Reads) and decided.query.cuts


def _studio_decides(
    request: ChartRequest, view: dict[str, Any], *, rolls: bool
) -> ChartIntent | ChartRefusal | Reads | None:
    """Studio's `decide` of `request` before any read, on a frame whose view rolls as
    `rolls` says, its StatVar bound as a Studio chart binds it."""
    bound = {
        **view,
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:aid"], "total_count": 1},
            *view["dimensions"],
        ],
    }
    request = replace(request, select={"stat_var": "dcid:aid"})
    return chart_intent.decide(request, bound, ChartFacts(rolls=rolls), Placement(), limits=LIMITS)


@pytest.mark.parametrize(
    ("recipe", "window"),
    [("ranked_bar", {"start": "2023", "end": "2023"}), ("trend", None)],
)
async def test_studio_and_mcp_cut_a_default_placed_compare_at_a_pinned_period(
    held: Hold, recipe: str, window: dict[str, Any] | None
) -> None:
    """A compare over the cap with no window is cut by Studio and by `/mcp` at a concrete
    period, 2023, the one most of its donors hold, for every recipe, and a ranked bar is
    drawn there, so no cut is taken at a latest period that would move."""
    count = max(CAPS[recipe], LIMITS.series_per_component) + 1
    await held(DEU, _growing(_MEMBERS[:count], _years(2021, 2023)))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:count], coverage=["2021", "2023"])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": recipe, "compare": "financingProvider"}, executor
    )

    assert _studio_cuts(count)
    assert result.ok, result.text
    assert "with a value in 2023." in result.text
    intent = _write_of(executor)["intent"]
    assert intent.get("window") == window
    assert len(intent["select"]["financingProvider"]) == CAPS[recipe]
    assert executor.tools() == ["describe_frame", "write_component"]


class _Described:
    """An executor answering `describe_frame` with `view` and every write as stored."""

    def __init__(self, view: Mapping[str, Any]) -> None:
        self.view = view
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        if tool == "describe_frame":
            return OpResult(
                op=tool,
                content=[TextContent(type="text", text=json.dumps(self.view))],
                structured_content=dict(self.view),
            )
        return OpResult(op=tool, content=[TextContent(type="text", text="written")], meta=_RESOLVED)


async def test_a_default_placed_compare_is_pinned_at_the_period_studio_pins_it() -> None:
    """Of 8 donors, 3 report 2023. Studio places the card at the latest period every
    selected series holds (`frame_latest_shared_period`), 2022, read from the frame's
    rows, and `/mcp` places its ranked bar there too (`harness.cards.charts.intent.decide`),
    where the frame's coverage ends at 2023."""
    donors = [f"country/D{i:02d}" for i in range(8)]
    rows = [
        {**drawn_cards.coordinates(donor), "time_period": period, "value": 1.0}
        for i, donor in enumerate(donors)
        for period in ("2021", "2022") + (("2023",) if i < 3 else ())
    ]
    frame = Frame.build(role_keys=["observationAbout"], rows=rows)
    columns = ["observationAbout"]
    assert frame_latest_shared_period(FrameColumns(frame), select={}, columns=columns) == "2022"
    store = InMemoryMaterialisationStore()
    trace = MaterialisationTrace(upstream_trace={"graph_revision": "rev_test", "facets": []}, **DEU)
    await hold_root(store, FrameRef(**DEU), frame=frame, trace=trace)
    view = {
        "dimensions": [
            {"name": "observationAbout", "values": donors, "total_count": 8, "plural": True},
            {"name": "stat_var", "values": [drawn_cards.STAT_VAR], "total_count": 1},
        ],
        "coverage": ["2021", "2023"],
        "series_count": 8,
    }
    executor = _Described(view)
    set_store(store)
    try:
        result = await run_chart({"frame_ref": DEU, "recipe": "ranked_bar"}, executor)
    finally:
        set_store(None)

    assert result.ok, result.text
    [write] = [arguments for tool, arguments in executor.calls if tool == "write_component"]
    assert write["intent"]["window"] == {"start": "2022", "end": "2022"}
    assert [tool for tool, _ in executor.calls] == ["describe_frame", "write_component"]


@pytest.mark.parametrize(
    ("period", "before"),
    [
        ("2022", "2021"),
        ("2022-Q4", "2022-Q3"),
        ("2022-Q1", "2021-Q4"),
        ("2022-12", "2022-11"),
        ("2022-01", "2021-12"),
        ("2015/2022", None),
    ],
)
def test_the_period_before_one_keeps_its_grain(period: str, before: str | None) -> None:
    """A headline's change is from the period before the one it draws, in the period's own
    grain, for a year, a quarter or a month; a span has none."""
    assert previous_period(period) == before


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
        rolling=RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE),
    )

    written = any(tool == "write_component" for tool, _ in executor.calls)
    refused_over_cap = result.refusal is not None and result.refusal["code"] == "show_over_cap"
    assert isinstance(studio, ChartIntent) == uncounted
    assert (studio_cuts or uncounted) == written
    assert written != refused_over_cap


@pytest.mark.parametrize(
    ("unit", "derivation"),
    [("Percent", "difference"), ("SDG_PERCENT", "difference"), (None, "percent_change")],
    ids=["share", "sdg-percent", "currency"],
)
async def test_a_headline_on_a_share_states_its_change_in_points(
    held: Hold, unit: str | None, derivation: str
) -> None:
    """A headline built new on a series in a percent unit states the `difference`, which
    reads in percentage points, where the default asks a percent change; one in a
    currency keeps the percent change. The unit is the one the rows it binds hold. A
    revise of a share headline stored with a percent change, through `decide`, writes the
    difference."""
    await held(DEU, _pinned_late(), unit=unit or "USDollar")
    view = _view(sorted(_pinned_late()), coverage=["2015", "2022"], unit=unit)
    created = {"recipe": "headline", "compare": "financingProvider", "show": [_MEMBERS[2]]}

    stored = await _created(view, {**created, "window": _HEADLINE_WINDOW})

    assert stored["change"] == {"derivation": derivation, "basis": ["2018", "2021"]}
    stored["change"] = {**stored["change"], "derivation": "percent_change"}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[view],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {
            "component_id": "cmp_1",
            "write_token": "cmw_1",
            "window": {"start": "2019", "end": "2021"},
        },
        executor,
    )

    assert result.ok, result.text
    patch = _write_of(executor)["intent"]
    assert {**stored, **patch}["change"] == {"derivation": derivation, "basis": ["2019", "2021"]}


# ----------------------------------------------------------------------------
# Periods at the frame's grain, one write path, bounded reads


async def test_a_headline_window_of_years_reads_its_change_at_the_frames_grain(
    held: Hold,
) -> None:
    """A headline over a window of years on a monthly frame reads each end at the
    frame's grain, the last month of each year, so the change between them holds."""
    months = [f"{year}-{month:02d}" for year in (2023, 2024) for month in range(1, 13)]
    await held(DEU, _growing(_MEMBERS[:2], months))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:2], coverage=["2023-01", "2024-12"])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {
            "frame_ref": DEU,
            "recipe": "headline",
            "compare": "financingProvider",
            "show": [_MEMBERS[1]],
            "window": {"start": "2023", "end": "2024"},
        },
        executor,
    )

    assert result.ok, result.text
    intent = _write_of(executor)["intent"]
    assert intent["change"] == {"derivation": "percent_change", "basis": ["2023", "2024"]}
    assert intent["window"] == {"start": "2023", "end": "2024"}


@pytest.mark.parametrize(
    ("limits", "members", "kept"),
    [
        (LIMITS, 12, 8),
        (LIMITS, 9, 8),
        (dataclasses.replace(LIMITS, line_chart_series=10), 9, 9),
        (
            ChartLimits(
                line_chart_series=3, series_per_component=5, table_rows=40, points_per_series=7
            ),
            12,
            3,
        ),
    ],
    ids=["today", "nine-today", "nine-raised", "lowered"],
)
@pytest.mark.parametrize("revise", [False, True], ids=["create", "revise"])
async def test_a_trend_over_its_lines_is_cut_before_its_one_write(
    held: Hold,
    monkeypatch: pytest.MonkeyPatch,
    revise: bool,
    limits: ChartLimits,
    members: int,
    kept: int,
) -> None:
    """Providers counted past the lines a trend draws under the admitted release are
    cut, on a create and a revise alike, to the largest before its one write, through
    the one write path: twelve or nine to 8 under today's table, twelve to 3 under a
    lowered one. Nine are drawn whole when the release raises the cap to 10."""
    admit(monkeypatch, limits)
    await held(DEU, _growing(_MEMBERS[:members], _years(2016, 2022)))
    view = _view(_MEMBERS[:members], coverage=["2016", "2022"])
    if revise:
        stored = {**_TREND, "select": {"financingProvider": _MEMBERS[:2]}}
        executor = _Answers(
            describe_component=[_described("cmp_1", stored)],
            describe_frame=[view],
            write_component=[_written("cmp_1", "cmw_1")],
        )
        arguments: dict[str, Any] = {
            "component_id": "cmp_1",
            "write_token": "cmw_1",
            "compare": "financingProvider",
            "title": "Aid",
        }
    else:
        executor = _Answers(describe_frame=[view], write_component=[_written("cmp_1", "cmw_1")])
        arguments = {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider"}

    result = await run_chart(arguments, executor)

    assert result.ok, result.text
    (cut,) = [args for tool, args in executor.calls if tool == "write_component"]
    drawn = cut["intent"]["select"]["financingProvider"]
    assert sorted(drawn) == _MEMBERS[members - kept : members]
    if kept == members:
        assert "largest" not in result.text
    else:
        assert f"It shows the {kept} largest of the {members} providers" in result.text
    assert result.expansion == ("write_component",)


def _headline(show: str, **arguments: Any) -> dict[str, Any]:
    return {
        "frame_ref": DEU,
        "recipe": "headline",
        "compare": "financingProvider",
        "show": [show],
        **arguments,
    }


@pytest.mark.parametrize(
    ("first", "noted"),
    [pytest.param(-1.0, True, id="not-positive"), pytest.param(2.0, False, id="positive")],
)
async def test_a_headline_says_why_only_when_its_first_value_is_not_positive(
    held: Hold, first: float, noted: bool
) -> None:
    """A headline whose value at the period before is not positive states no change and
    says why; one that states its change says nothing of it."""
    await held(DEU, {_MEMBERS[0]: {"2021": 3.0, "2022": first, "2023": 4.0}})
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:1], coverage=["2021", "2023"])],
        write_component=[_WROTE],
    )

    result = await run_chart(_headline(_MEMBERS[0]), executor)

    assert result.ok, result.text
    assert ("change" in _write_of(executor)["intent"]) is not noted
    assert ("It shows the value with no change" in result.text) is noted


class _Slow:
    """An executor whose `describe_frame` and `describe_component` take `delay` seconds."""

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.calls: list[str] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append(tool)
        await asyncio.sleep(self.delay)
        if tool == "describe_component":
            return op_result(tool, _described("cmp_1", DEU_TREND))
        return op_result(tool, _view(_MEMBERS[:4], coverage=["2015", "2022"]))


@pytest.mark.parametrize("read", ["describe_frame", "describe_component", "verdict", "recipe"])
async def test_a_read_before_the_write_that_runs_past_the_reserve_refuses_to_repeat(
    monkeypatch: pytest.MonkeyPatch, read: str
) -> None:
    """Every read before the write ends by the call's deadline less the write's reserve:
    a frame's view, a stored chart, a frame's record and its recipe. One still running
    then refuses to repeat after a wait, `service_unavailable`, or for the recipe, whose
    lateness leaves whether the frame rolls unknown, `rolling_replay_pending`, and
    nothing is written."""
    executor = _Slow(5.0 if read in {"describe_frame", "describe_component"} else 0.0)
    rolling = None
    if read == "verdict":

        async def slow_verdict(*pair: Any, logger: Any) -> Any:
            await asyncio.sleep(5.0)

        monkeypatch.setattr(chart, "frame_verdict", slow_verdict)
    if read == "recipe":

        async def slow_frame(frame: Any) -> Any:
            await asyncio.sleep(5.0)

        rolling = SimpleNamespace(frame=slow_frame)
    arguments: dict[str, Any] = (
        {"component_id": "cmp_1", "write_token": "cmw_1", "show": _MEMBERS[:2]}
        if read == "describe_component"
        else _headline(_MEMBERS[0])
    )
    started = time.monotonic()

    with use_call_deadline(CallDeadline.after(readers.WRITE_RESERVE_S + 0.2)):
        result = await run_chart(arguments, executor, rolling=rolling)  # ty: ignore[invalid-argument-type]

    assert time.monotonic() - started < 2.0
    assert result.refusal is not None
    # A recipe read still running leaves whether the frame rolls unknown, as a
    # retryable recipe read does.
    code = "rolling_replay_pending" if read == "recipe" else "service_unavailable"
    assert (result.refusal["code"], result.refusal["retry_mode"]) == (
        code,
        RetryMode.RETRY_AFTER_DELAY,
    )
    assert result.refusal["retry_after_s"] > 0
    assert "write_component" not in executor.calls


@pytest.mark.parametrize("view_rolls", [True, False], ids=["view-rolls", "recipe-rolls"])
async def test_a_headline_on_a_rolling_frame_states_its_change_from_the_latest(
    rolling_scene: Scene, view_rolls: bool
) -> None:
    """A headline on a frame whose periods move with the data, as its view says or as
    only its recipe does, states the change from the period before the latest to the
    latest, counted from the latest, and no fixed window."""
    if view_rolls:
        view = {
            "rolling": True,
            "dimensions": [
                {"name": "stat_var", "values": [STAT_VAR], "total_count": 1},
                {"name": "reporter", "values": list(REPORTERS), "total_count": 3},
            ],
            "coverage": ["2019", "2022"],
            "series_count": 3,
        }
        executor: Any = _Answers(
            describe_frame=[
                ToolResult(
                    content=[TextContent(type="text", text=json.dumps(view))],
                    structured_content=view,
                )
            ],
            write_component=[_WROTE],
        )
        frame, rolling = DEU, None
    else:
        ref, _ = await rolling_scene.rolling()
        executor = _Rolling()
        frame = ref.model_dump()
        rolling = RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE)

    result = await run_chart(
        {"frame_ref": frame, "recipe": "headline", "compare": "reporter", "show": [FRANCE]},
        executor,
        rolling=rolling,
    )

    assert result.ok, result.text
    [write] = [args for tool, args in executor.calls if tool == "write_component"]
    intent = write["intent"]
    assert intent["change"]["basis"] == [{"anchor": "latest", "offset": -1}, LATEST]
    assert "window" not in intent


async def test_a_cut_bar_with_a_window_of_years_is_drawn_at_the_period_it_was_cut_at(
    held: Hold,
) -> None:
    """A ranked bar of 25 donors over a window of 2019 to 2022 is cut at 2022 and drawn
    there, so its bars show the values its members were ranked by."""
    await held(DEU, _growing(_MEMBERS[:25], _years(2019, 2022)))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:25], coverage=["2019", "2022"])],
        write_component=[_WROTE],
    )

    result = await run_chart(
        {
            "frame_ref": DEU,
            "recipe": "ranked_bar",
            "compare": "financingProvider",
            "window": {"start": "2019", "end": "2022"},
        },
        executor,
    )

    assert result.ok, result.text
    intent = _write_of(executor)["intent"]
    assert intent["window"] == {"start": "2022", "end": "2022"}
    assert len(intent["select"]["financingProvider"]) == CAPS["ranked_bar"]


def _described_view(dimensions: list[dict[str, Any]]) -> ToolResult:
    view = {"dimensions": dimensions, "coverage": ["2015", "2022"], "series_count": 30}
    return ToolResult(
        content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
    )


_THIRTY_VARS = [f"dcid:Var{n:02d}" for n in range(30)]


@pytest.mark.parametrize(
    ("beside", "outcome"),
    [
        pytest.param(
            {"name": "financingRecipient", "values": ["country/KEN"], "total_count": 1},
            "written",
            id="bound-beside-one-value",
        ),
        pytest.param(None, "show_over_cap", id="nothing-to-bind"),
    ],
)
async def test_a_chart_naming_a_compare_never_asks_for_every_series(
    beside: dict[str, Any] | None, outcome: str
) -> None:
    """A trend comparing thirty StatVars, more than it draws, binds the frame's one
    dimension of one value and leaves the compare unbound, never the empty select that
    asks for every series. With no such dimension it refuses `show_over_cap`, pointing
    to `show`, after the frame's read alone."""
    dimensions = [{"name": "stat_var", "values": _THIRTY_VARS, "total_count": 30}]
    if beside is not None:
        dimensions.append(beside)
    executor = _Answers(describe_frame=[_described_view(dimensions)], write_component=[_WROTE])

    result = await run_chart({"frame_ref": DEU, "recipe": "trend", "compare": "stat_var"}, executor)

    if outcome == "written":
        assert result.ok, result.text
        assert _write_of(executor)["intent"]["select"] == {"financingRecipient": "country/KEN"}
    else:
        assert result.refusal is not None
        assert result.refusal["code"] == "show_over_cap"
        assert result.refusal["fix"]["argument"] == "show"
        assert executor.tools() == ["describe_frame"]


async def test_a_chart_of_every_series_whose_rows_are_unread_refuses_to_repeat() -> None:
    """A chart with no compare over a frame of one recipient and no StatVar column asks
    for every series; its rows cannot be read, so it refuses `service_unavailable`, to
    repeat after a wait, and dfo-apis' `select_invalid` reaches no caller."""
    dimensions = [{"name": "financingRecipient", "values": ["country/KEN"], "total_count": 1}]
    executor = _Answers(describe_frame=[_described_view(dimensions)])

    result = await run_chart({"frame_ref": DEU, "recipe": "trend"}, executor)

    assert result.refusal is not None
    assert (result.refusal["code"], result.refusal["retry_mode"]) == (
        "service_unavailable",
        "retry_after_delay",
    )
    assert executor.tools() == ["describe_frame"]


_TWO_DIMENSIONS = words.FrameView.parse(
    DEU,
    {
        "dimensions": [
            {"name": "stat_var", "values": [ODA], "total_count": 1},
            {"name": "financingProvider", "values": _MEMBERS[:3], "total_count": 3},
        ]
    },
)


@pytest.mark.parametrize(
    ("rule", "refusal", "code", "mode", "fix"),
    [
        pytest.param(
            "select_shape",
            {"code": "select_invalid", "retry_mode": "correct_and_retry", "message": "shape"},
            "select_invalid",
            "correct_and_retry",
            {},
            id="shape-passes-through",
        ),
        pytest.param(
            "no_covering_select",
            {"code": "select_invalid", "retry_mode": "correct_and_retry", "message": "x"},
            "chart_dimension_unbound",
            "correct_and_retry",
            {"dimensions": {"financingProvider": _MEMBERS[:3]}},
            id="no-covering-select",
        ),
        pytest.param(
            "rows_unread",
            {"code": "select_invalid", "retry_mode": "correct_and_retry", "message": "x"},
            "service_unavailable",
            "retry_after_delay",
            {},
            id="rows-unread",
        ),
        pytest.param(
            "reads_exhausted",
            {"code": "chart_not_drawn", "retry_mode": "do_not_retry", "message": "x"},
            "chart_not_drawn",
            "do_not_retry",
            {},
            id="reads-exhausted",
        ),
        pytest.param(
            "listed_over_cap",
            {
                "code": "show_over_cap",
                "retry_mode": "correct_and_retry",
                "message": "x",
                "fix": {"dimension": "financingProvider", "cap": 8, "listed": 10},
            },
            "show_over_cap",
            "correct_and_retry",
            {"argument": "show", "cap": 8},
            id="listed-over-cap",
        ),
    ],
)
def test_a_refusal_decide_gives_is_worded_by_its_rule(
    rule: str, refusal: dict[str, Any], code: str, mode: str, fix: dict[str, Any]
) -> None:
    """`/mcp` words each of decide's refusals by the rule that refused it: only an
    empty select no select names every series of becomes `chart_dimension_unbound`,
    with the fix `bind` gives that code, naming the plural dimensions alone; a shape the platform refuses keeps its own
    `select_invalid` and words, and every rule keeps the retry mode it gives."""
    error = revise_.decide_refused(
        ChartRefusal(refusal=refusal, rule=rule),  # ty: ignore[invalid-argument-type]
        recipe="trend",
        view=_TWO_DIMENSIONS,
    )

    assert (error.code, error.retry_mode.value, error.fix) == (code, mode, fix)
    if rule == "select_shape":
        assert error.message == "shape"


@pytest.mark.parametrize("show", [None, _MEMBERS[:3]], ids=["every-value", "shown"])
async def test_a_bar_under_its_cap_adds_no_note(held: Hold, show: list[str] | None) -> None:
    """A ranked bar of four donors drawn at 2022, whether it draws every donor or the
    three `show` names, is cut by nothing, so its answer carries no note: the lead says
    what it shows."""
    await held(DEU, _growing(_MEMBERS[:4], _years(2015, 2022)))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2022"])],
        write_component=[_WROTE],
    )
    arguments: dict[str, Any] = {"frame_ref": DEU, "recipe": "ranked_bar"}
    if show is not None:
        arguments["show"] = show

    result = await run_chart(arguments, executor)

    assert result.ok, result.text
    assert len(result.text.splitlines()) == 1
    # The period goes out as the bar's window; the lead states it from the resolved
    # revision (presentation `drawn_text`, pinned by the `bar_chart.txt` golden).
    [(_, written)] = [call for call in executor.calls if call[0] == "write_component"]
    assert written["intent"]["window"] == {"start": "2022", "end": "2022"}


async def test_a_read_the_chart_stops_waiting_on_runs_on_to_its_end() -> None:
    """A recipe read still running at the call's deadline less the write's reserve is
    shielded: the chart refuses to repeat, and the read goes on, so a retry joining it
    finds it done."""
    ended = asyncio.Event()

    async def slow_frame(frame: Any) -> Any:
        await asyncio.sleep(0.5)
        ended.set()

    with use_call_deadline(CallDeadline.after(readers.WRITE_RESERVE_S + 0.1)):
        result = await run_chart(
            _headline(_MEMBERS[0]),
            _Slow(0.0),
            rolling=SimpleNamespace(frame=slow_frame),  # ty: ignore[invalid-argument-type]
        )
    assert result.code == "rolling_replay_pending"
    async with asyncio.timeout(2):
        await ended.wait()


async def test_a_headline_with_no_coverage_stated_reads_its_change(held: Hold) -> None:
    """A headline over a window of years asks for its rows' values to check its change,
    though a view stating no coverage reads no period, so the change holds."""
    await held(DEU, _growing(_MEMBERS[:2], _years(2020, 2022)))
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:2], coverage=None)], write_component=[_WROTE]
    )

    result = await run_chart(
        _headline(_MEMBERS[1], window={"start": "2021", "end": "2022"}), executor
    )

    assert result.ok, result.text
    assert _write_of(executor)["intent"]["change"]["basis"] == ["2021", "2022"]


# ----------------------------------------------------------------------------
# One driver, one binder


async def test_a_decision_past_its_reads_reaches_the_caller_in_the_charts_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decision that keeps asking for reads is refused `chart_not_drawn`, not to
    repeat, worded by the chart's table and not in the sentence Studio's model reads."""

    def asks_again(*_: Any, **__: Any) -> Reads:
        return Reads(query=PlacementQuery(type="line_chart", select={}, view={}))

    monkeypatch.setattr(read_protocol, "decide", asks_again)
    executor = _Answers(describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2022"])])

    result = await run_chart({"frame_ref": DEU, "recipe": "trend"}, executor)

    assert result.refusal is not None
    assert (result.refusal["code"], result.refusal["retry_mode"]) == (
        "chart_not_drawn",
        "do_not_retry",
    )
    assert result.refusal["message"] != read_protocol.PLACEMENT_FAULT


async def test_a_fitting_compare_on_a_frame_with_no_one_value_column_is_drawn_whole() -> None:
    """A compare of four donors, which a trend draws whole, on a frame holding no other
    column, is written listing all four: no other dimension needs binding."""
    view = {
        "dimensions": [{"name": "financingProvider", "values": _MEMBERS[:4], "total_count": 4}],
        "coverage": ["2015", "2022"],
        "series_count": 4,
    }
    executor = _Answers(
        describe_frame=[
            ToolResult(
                content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
            )
        ],
        write_component=[_WROTE],
    )

    result = await run_chart({"frame_ref": DEU, "recipe": "trend"}, executor)

    assert result.ok, result.text
    assert _write_of(executor)["intent"]["select"] == {"financingProvider": _MEMBERS[:4]}


async def test_a_window_revise_keeps_the_compare_a_chart_was_created_with(held: Hold) -> None:
    """A trend created comparing four donors, listed whole, keeps that compare when a
    revise names only its window: the select it patches is the stored one."""
    await held(DEU, _growing(_MEMBERS[:4], _years(2015, 2022)))
    created = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2022"])],
        write_component=[_WROTE],
    )
    assert (
        await run_chart(
            {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider"}, created
        )
    ).ok
    stored = {**_write_of(created)["intent"]}
    revised = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2022"])],
        write_component=[_written("cmp_1", "cmw_1")],
    )
    window = {"start": "2018", "end": "2020"}

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "window": window}, revised
    )

    assert result.ok, result.text
    assert _write_of(revised)["intent"] == {"window": window}


async def test_a_cancelled_chart_leaves_no_read_s_failure_unretrieved() -> None:
    """A chart cancelled while its recipe read runs leaves the read running, held to its
    end; a read that then fails has its failure retrieved, so the loop reports none."""
    reported: list[dict[str, Any]] = []
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(lambda _, context: reported.append(context))
    started = asyncio.Event()

    async def failing_frame(frame: Any) -> Any:
        started.set()
        await asyncio.sleep(0.1)
        raise RuntimeError("recipe read failed")

    chart_call = asyncio.create_task(
        run_chart(
            _headline(_MEMBERS[0]),
            _Slow(0.0),
            rolling=SimpleNamespace(frame=failing_frame),  # ty: ignore[invalid-argument-type]
        )
    )
    await started.wait()
    chart_call.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await chart_call
    await asyncio.sleep(0.3)
    gc.collect()
    loop.set_exception_handler(None)

    assert [context.get("message") for context in reported] == []


@pytest.mark.parametrize(
    ("fault", "code", "mode"),
    [
        pytest.param(RuntimeError, "chart_not_drawn", "do_not_retry", id="fault"),
        pytest.param(
            pa.ArrowMemoryError, "service_unavailable", "retry_after_delay", id="memory-short"
        ),
    ],
)
async def test_a_fault_placing_a_chart_refuses_it_and_raises_nothing(
    monkeypatch: pytest.MonkeyPatch, fault: type[Exception], code: str, mode: str
) -> None:
    """A fault raised while placing a chart refuses that chart before its write, as
    Studio refuses it, and nothing raises out of `run_chart`: `chart_not_drawn`, not
    to repeat, and memory running short `service_unavailable`, to repeat after a
    wait."""

    def faults(*_: Any, **__: Any) -> Any:
        raise fault("placement failed")

    monkeypatch.setattr(read_protocol, "decide", faults)
    executor = _Answers(describe_frame=[_view(_MEMBERS[:12], coverage=["2015", "2022"])])

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider"}, executor
    )

    assert result.refusal is not None
    assert (result.refusal["code"], result.refusal["retry_mode"]) == (code, mode)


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

    monkeypatch.setattr(rolling_cards, "derived_recipe", unread)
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
        rolling=RollingCards(replay=None),
    )

    assert result.code == "show_over_cap"
    # Whether leaving show out would cut is not known, so it is not offered.
    assert "leave show out" not in (result.refusal or {})["message"]
    assert len(reads) == 1


async def test_a_headline_showing_two_values_is_refused_as_naming_no_one() -> None:
    """A headline draws one series, so a `show` naming two values is refused as a
    headline naming no one value, `headline_needs_one_series`, as one naming none is."""
    executor = _Answers(describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2022"])])

    result = await run_chart(
        {
            "frame_ref": DEU,
            "recipe": "headline",
            "compare": "financingProvider",
            "show": _MEMBERS[:2],
        },
        executor,
    )

    assert result.code == "headline_needs_one_series"
    assert executor.tools() == ["describe_frame"]


async def test_a_headline_revise_keeps_a_stat_var_compare() -> None:
    """A headline of one of three StatVars binds its compare, the StatVar, to one value.
    A revise naming only `show` reads that compare back from the stored select and
    patches the value."""
    stat_vars = ["dcid:VarA", "dcid:VarB", "dcid:VarC"]
    view = {
        "dimensions": [
            {"name": "stat_var", "values": stat_vars, "total_count": 3},
            {"name": "financingRecipient", "values": ["country/KEN"], "total_count": 1},
        ],
        "coverage": ["2015", "2022"],
        "series_count": 3,
    }
    stored = {"type": "stat_card", "frame_ref": DEU, "select": {"stat_var": "dcid:VarA"}}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[
            ToolResult(
                content=[TextContent(type="text", text=json.dumps(view))], structured_content=view
            )
        ],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "show": ["dcid:VarB"]}, executor
    )

    assert result.ok, result.text
    assert _write_of(executor)["intent"]["select"] == {"stat_var": "dcid:VarB"}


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
        rolling=RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE),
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
        rolling=RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE),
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

    monkeypatch.setattr(rolling_cards, "derived_recipe", unread)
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
        rolling=RollingCards(replay=None),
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

    monkeypatch.setattr(rolling_cards, "derived_recipe", unread)
    executor = _Rolling()

    result = await run_chart(
        {
            "frame_ref": ref.model_dump(),
            "recipe": "headline",
            "compare": "reporter",
            "show": [FRANCE],
        },
        executor,
        rolling=RollingCards(replay=None),
    )

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.ROLLING_REPLAY_PENDING
    assert result.refusal["retry_after_s"] == rolling_cards.CALLER_WAIT_RETRY_S


async def test_a_chart_cut_before_its_write_reads_whether_it_rolls_once(
    held: Hold, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trend of twelve providers is counted past its lines and cut before its one write;
    whether its frame rolls is read once."""
    await held(DEU, _growing(_MEMBERS[:12], _years(2015, 2022)))
    asked: list[Any] = []
    rolls = chart._McpReader.rolls

    async def counted(self: Any) -> bool:
        asked.append(self)
        return await rolls(self)

    monkeypatch.setattr(chart._McpReader, "rolls", counted)
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:12], coverage=["2015", "2022"])],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider"},
        executor,
        rolling=RollingCards(replay=None),
    )

    assert result.ok, result.text
    assert len(asked) == 1
    assert result.expansion == ("write_component",)


# The members each root's retrieval serves with their party kinds, by the letter its
# pairs are spelled with. A later root's cell wins a member two roots hold.
_ROOT_KINDS = {
    "a": {"donor/00": "party", "donor/01": "party"},
    "b": {"donor/01": "total", "donor/02": "total"},
    "c": {"donor/03": "party"},
    "d": {"donor/04": "party"},
    "e": {"donor/05": "party"},
}
_KINDS_SCOPE = {"entities": {"destination": ["country/KEN"]}}


def _kind_pair(letter: str) -> dict[str, str]:
    return {"spec_id": "spec_" + letter * 32, "content_version": "cv_" + letter * 32}


# The options of a retrieval `get_data` minted with `stat_vars: "sum"`.
_SUMMED_OPTIONS = {**DEFAULT_MINT_OPTIONS, "groupby": {"by": ["time_period"], "op": "sum"}}


def _kind_root(letter: str, *, summed: bool = False) -> dict[str, Any]:
    """A recipe root as dfo-apis' analysis runner stores it, minted from dataset
    `letter`, the first root with `_KINDS_SCOPE`, summed across its StatVars when
    `summed`."""
    scope = _KINDS_SCOPE if letter == "a" else {}
    pair = _kind_pair(letter)
    return MintRecord(
        frame=FrameRef(**pair),
        dataset=FrameRef(**pair),
        options=_SUMMED_OPTIONS if summed else dict(DEFAULT_MINT_OPTIONS),
        scope=scope,
    ).model_dump(mode="json")


class _KindsStore:
    """The frame store, holding each root's retrieval with its party kinds."""

    async def open(self, ref: Any) -> SimpleNamespace | None:
        kinds = _ROOT_KINDS.get(ref.content_version[-1])
        if kinds is None:
            return None
        frame = Frame.build(
            role_keys=["financingProvider", "financingProvider_party_kind"],
            rows=[
                {
                    "stat_var": STAT_VAR,
                    "financingProvider": member,
                    "financingProvider_party_kind": kind,
                    "time_period": "2024",
                    "value": 1.0,
                }
                for member, kind in kinds.items()
            ],
        )

        async def read(*, max_rows: int) -> tuple[Frame, Any]:
            return frame, None

        return SimpleNamespace(num_rows=frame.num_rows, read=read)


_DATASET_FRAME = _kind_pair("a")
_DERIVED_KIND_FRAME = {"spec_id": "ops_" + "f" * 32, "content_version": "ocv_" + "f" * 32}
# Each frame shape: the frame charted and the mint record the store holds for it
# (`None` for none).
_KIND_SHAPES: dict[str, tuple[dict[str, str], dict[str, Any] | None]] = {
    "dataset": (_DATASET_FRAME, _kind_root("a")),
    "summed": (_DATASET_FRAME, _kind_root("a", summed=True)),
    "dataset-no-record": (_DATASET_FRAME, None),
    "derived": (_DERIVED_KIND_FRAME, _kind_root("a")),
}


class _StudioKindReads:
    """Studio's executor for a kinds read: each `get_data` serves the retrieval of the
    dataset it names."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def __call__(self, *, tool: str, args: dict[str, Any], on_progress: Any = None):
        self.sent.append(args)
        pair = _kind_pair(args["spec_id"][-1])
        return {"outcome": "ok", "frame_refs": [pair], "store_refs": [pair]}


class _McpKindReads:
    """`/mcp`'s child executor for a kinds read: each `get_data` serves the retrieval
    of the dataset it names, or is refused with `refused` when set."""

    def __init__(self, refused: ChildRefusal | None = None) -> None:
        self.sent: list[dict[str, Any]] = []
        self.refused = refused

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.sent.append(dict(arguments))
        if self.refused is not None:
            return OpResult(op=tool, content=[], child=self.refused, expansion=(tool,))
        pair = _kind_pair(arguments["spec_id"][-1])
        return OpResult(op=tool, content=[], structured_content={"frame_ref": pair})


def _kind_surfaces(monkeypatch: pytest.MonkeyPatch, shape: str) -> dict[str, str]:
    """The frame of `shape`, with the store answering as it states."""
    frame, record = _KIND_SHAPES[shape]
    monkeypatch.setattr(frame_rows, "get_frame_store", _KindsStore)

    async def verdict(spec_id: str, content_version: str, **_: Any) -> Any:
        if record is None:
            return verdict_of(FrameNotNamed())
        return verdict_of(read_mint_record(record))

    monkeypatch.setattr(frame_rows, "frame_verdict", verdict)
    return frame


@pytest.mark.parametrize("shape", list(_KIND_SHAPES))
async def test_both_surfaces_read_kinds_with_the_same_arguments(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    """Studio's `make_charts` and `/mcp`'s `chart` read a dataset frame's members' kinds
    by minting its own retrieval again: both send the same `get_data` call, with the
    record's scope, the arguments that shape its frame and `place_types`, and give the
    same kinds, so a cut of a typed role lists the same members. A dataset frame with no
    record and a derived frame send nothing and give none."""
    frame = _kind_surfaces(monkeypatch, shape)
    studio = _StudioKindReads()
    mcp = _McpKindReads()
    mcp_reader = chart._McpReader(
        view=cast(Any, SimpleNamespace(frame=frame)), run=chart._Run(executor=mcp)
    )

    studio_frame = {"ref": frame, "view": {}, "store_ref": frame}
    studio_kinds = await budgets.read_kinds(studio_frame, studio)
    mcp_kinds = await mcp_reader.kinds()

    assert studio.sent == mcp.sent
    assert studio_kinds == mcp_kinds
    if shape in {"dataset-no-record", "derived"}:
        assert (mcp.sent, mcp_kinds) == ([], None)
        return
    summed = {"stat_vars": "sum"} if shape == "summed" else {}
    assert mcp.sent == [
        {"spec_id": _DATASET_FRAME["spec_id"], "scope": _KINDS_SCOPE, **summed, "place_types": True}
    ]
    assert mcp_kinds == {"financingProvider": _ROOT_KINDS["a"]}


@pytest.mark.parametrize(("left_s", "sent"), [(None, 1), (30.0, 1), (0.0, 0)])
async def test_studio_reads_kinds_within_the_turns_time(
    monkeypatch: pytest.MonkeyPatch, left_s: float | None, sent: int
) -> None:
    """Studio reads a frame's kinds within the time left of the turn, as its fetches
    call `get_data`: with no time left it sends no call and ends as one the turn has no
    time left for (`_TurnTimeSpent`)."""
    frame = _kind_surfaces(monkeypatch, "dataset")
    studio = _StudioKindReads()
    monkeypatch.setattr(budgets, "turn_time_left", lambda: left_s)
    studio_frame = {"ref": frame, "view": {}, "store_ref": frame}

    if sent:
        assert await budgets.read_kinds(studio_frame, studio) is not None
    else:
        with pytest.raises(budgets._TurnTimeSpent):
            await budgets.read_kinds(studio_frame, studio)

    assert len(studio.sent) == sent


class _KindsAnswers(_Answers):
    """`_Answers`, with each `get_data` a kinds read sends served as `_McpKindReads`
    serves it."""

    def __init__(self, *, refused: ChildRefusal | None = None, **answers: list[ToolResult]):
        super().__init__(**answers)
        self.kind_reads = _McpKindReads(refused)

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool == "get_data":
            self.calls.append((tool, dict(arguments)))
            return await self.kind_reads.call(tool, arguments)
        return await super().call(tool, arguments)


async def _twelve_providers_held() -> InMemoryMaterialisationStore:
    """A store holding the dataset frame `DEU`: twelve providers' aid from 2015 to 2022,
    its rows carrying no kinds, and its mint record."""
    frame = Frame.build(
        role_keys=["financingProvider"],
        rows=[
            {
                "stat_var": ODA,
                "financingProvider": donor,
                "time_period": period,
                "value": float(n + 1),
                "unit": "USDollar",
            }
            for n, donor in enumerate(_MEMBERS[:12])
            for period in _years(2015, 2022)
        ],
    )
    store = InMemoryMaterialisationStore()
    trace = MaterialisationTrace(upstream_trace={"graph_revision": "rev_test", "facets": []}, **DEU)
    await hold_root(store, FrameRef(**DEU), frame=frame, trace=trace)
    return store


def _kinds_refusal(retry_mode: RetryMode, retry_after_s: float | None) -> ChildRefusal:
    return ChildRefusal(
        tool="get_data",
        code="service_unavailable" if retry_mode == RetryMode.RETRY_AFTER_DELAY else "over_ceiling",
        retry_mode=retry_mode,
        retry_after_s=retry_after_s,
        upstream_code=None,
        data={},
        argument=None,
    )


@pytest.mark.parametrize(
    ("refused", "code", "retry_after_s"),
    [
        (_kinds_refusal(RetryMode.RETRY_AFTER_DELAY, 12.0), "service_unavailable", 12.0),
        (
            _kinds_refusal(RetryMode.RETRY_AFTER_DELAY, None),
            "service_unavailable",
            words.READS_RETRY_S,
        ),
        (_kinds_refusal(RetryMode.DO_NOT_RETRY, None), "show_over_cap", None),
    ],
    ids=["retry-after", "retry-default", "for-good"],
)
async def test_a_kinds_read_refused_for_now_refuses_the_chart_to_repeat(
    monkeypatch: pytest.MonkeyPatch,
    refused: ChildRefusal,
    code: str,
    retry_after_s: float | None,
) -> None:
    """A trend of twelve providers on a dataset frame whose rows carry no kinds is cut
    by kinds `get_data` reads. A read refused for now, such as one with no mint slot
    free, refuses the chart `service_unavailable`, to repeat after the child's
    `retry_after_s` or `harness.public_mcp.tools.chart.words.READS_RETRY_S`; a read refused for
    good gives no kinds, so the
    chart is not cut and refuses `show_over_cap`."""
    store = await _twelve_providers_held()
    executor = _KindsAnswers(
        refused=refused,
        describe_frame=[_view(_MEMBERS[:12], coverage=["2015", "2022"])],
        write_component=[_WROTE],
    )

    set_store(store)
    try:
        result = await run_chart(
            {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider"}, executor
        )
    finally:
        set_store(None)

    assert executor.tools().count("get_data") == 1
    assert result.code == code
    assert (result.refusal or {}).get("retry_after_s") == retry_after_s


async def test_a_derived_frame_over_a_typed_retrieval_is_cut_with_no_kinds_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`/mcp`'s `get_data` always asks for the type columns
    (`test_combined_mcp.test_a_public_get_data_always_asks_for_the_type_columns`), so
    its frame's rows carry each provider's kind. dfo-apis' analysis engine keeps them
    through an aggregate by provider, so a trend of twelve providers on the derived
    frame, ten of them parties and two totals, is cut to the largest eight parties from
    its own rows, with no `get_data` call."""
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
    assert "get_data" not in executor.tools()
    (written,) = [arguments for tool, arguments in executor.calls if tool == "write_component"]
    assert written["intent"]["select"]["financingProvider"] == members[9:1:-1]


# The pair a kinds read's `get_data` serves in `test_every_cut_a_refusal_offers_is_drawn`.
_KINDS_SERVED = {"spec_id": "spec_" + "9" * 32, "content_version": "cv_" + "9" * 32}


class _KindsServed(_Answers):
    """`_Answers`, each `get_data` a kinds read sends served under `_KINDS_SERVED`."""

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool != "get_data":
            return await super().call(tool, arguments)
        self.calls.append((tool, dict(arguments)))
        return OpResult(op=tool, content=[], structured_content={"frame_ref": _KINDS_SERVED})


def _twelve(kinds: Mapping[str, str] | None) -> Frame:
    """Twelve providers' aid from 2015 to 2022, the largest the last, each beside its
    kind in `kinds` when given, and only those `kinds` names."""
    return Frame.build(
        role_keys=["financingProvider", *([_KIND] if kinds else [])],
        rows=[
            {
                "stat_var": ODA,
                "financingProvider": donor,
                **({_KIND: kinds[donor]} if kinds else {}),
                "time_period": period,
                "value": float(n + 1),
                "unit": "USDollar",
            }
            for n, donor in enumerate(_MEMBERS[:12])
            if not kinds or donor in kinds
            for period in _years(2015, 2022)
        ],
    )


_PARTY_KINDS = dict.fromkeys(_MEMBERS[:12], "party")


@pytest.mark.parametrize(
    ("frame", "record", "served", "offered"),
    [
        (DEU, DEFAULT_MINT_OPTIONS, _PARTY_KINDS, True),
        (DEU, DEFAULT_MINT_OPTIONS, {**_PARTY_KINDS, _MEMBERS[11]: "untyped"}, True),
        (DEU, None, _PARTY_KINDS, False),
        (DEU, {**DEFAULT_MINT_OPTIONS, "format": "csv"}, _PARTY_KINDS, False),
        (_DERIVED_KIND_FRAME, None, None, False),
        (_DERIVED_KIND_FRAME, None, _PARTY_KINDS, True),
    ],
    ids=[
        "dataset",
        "dataset-untyped-largest",
        "dataset-no-record",
        "dataset-options-unsent",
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
    frame whose own retrieval can be minted again with kinds, an `untyped` provider
    left out as another kind, and on a derived frame whose rows carry kinds. A dataset
    frame with no record or one minted with options no `get_data` call sends, and a
    derived frame whose rows carry none, are not offered it. Each offer, taken, draws
    the cut."""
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


class _KindsRefused(_Answers):
    """`_Answers`, refusing a kinds read's `get_data` for now, as a mint still running is."""

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool != "get_data":
            return await super().call(tool, arguments)
        self.calls.append((tool, dict(arguments)))
        refusal = {"code": "service_unavailable", "retry_mode": "retry_after_delay"}
        return OpResult(op=tool, content=[], refusal={**refusal, "retry_after_s": 7.0})


# The row budget of a kinds read's faults; the rows other reads hold of it while a
# chart is drawn under `no-budget`; and the rows of the kinds read's frame under each
# budget fault: within the budget but over its free rows, and over the whole budget.
_KINDS_BUDGET = 1_000
_HELD_ROWS = 900
_BUDGET_ROWS = {"no-budget": 500, "no-budget-ever": 2_000}


class _KindsServedAs:
    """The store `held`, whose frame under `_KINDS_SERVED` opens as `fault` says: with
    more rows than `_KINDS_BUDGET` leaves free (`no-budget`) or holds at all
    (`no-budget-ever`), or failing with a store error that may pass (`store-failed`) or
    that the same pair meets again (`store-failed-for-good`)."""

    def __init__(self, held: InMemoryMaterialisationStore, fault: str) -> None:
        self.held = held
        self.fault = fault

    async def open(self, ref: FrameRef) -> Any:
        if ref.content_version != _KINDS_SERVED["content_version"]:
            return await self.held.open(ref)
        if self.fault in _BUDGET_ROWS:
            return SimpleNamespace(num_rows=_BUDGET_ROWS[self.fault], read=None)
        if self.fault == "store-failed":
            raise OSError("connection reset")
        if self.fault == "store-failed-for-good":
            raise FrameIntegrityError(ref, reason="sha256 mismatch")
        return await self.held.open(ref)


_RETRY = ("service_unavailable", RetryMode.RETRY_AFTER_DELAY)
_UNCUT = ("show_over_cap", RetryMode.CORRECT_AND_RETRY)


@pytest.mark.parametrize(
    ("fault", "refused"),
    [
        ("record-unread", _RETRY),
        ("refused-for-now", _RETRY),
        ("no-budget", _RETRY),
        ("store-failed", _RETRY),
        ("no-budget-ever", _UNCUT),
        ("store-failed-for-good", _UNCUT),
        ("moved-on", _UNCUT),
        ("no-kind-column", _UNCUT),
    ],
)
async def test_a_kinds_read_that_fails_refuses_the_call_by_whether_a_repeat_can_cut(
    monkeypatch: pytest.MonkeyPatch, fault: str, refused: tuple[str, str]
) -> None:
    """A trend of twelve providers on a dataset frame whose rows carry no kinds needs them
    read for its cut. A read that fails for now refuses `service_unavailable` to repeat,
    as Studio refuses it: its mint record unread just now, its `get_data` refused for now,
    or its served frame unread for rows other reads hold or a store error that may pass. A
    served frame larger than the whole row budget, a store error the same pair meets
    again, a read of a dataset that has moved on, which leaves a member out, and a read
    that gives the role no kinds refuse `show_over_cap`, as a chart no ranking cuts."""
    store = InMemoryMaterialisationStore()
    trace = MaterialisationTrace(upstream_trace={"graph_revision": "rev_test", "facets": []}, **DEU)
    await hold_root(store, FrameRef(**DEU), frame=_twelve(None), trace=trace)
    served: dict[str, str] | None = dict(_PARTY_KINDS)
    if fault == "moved-on":
        del served[_MEMBERS[0]]
    if fault == "no-kind-column":
        served = None
    await store.put(FrameRef(**_KINDS_SERVED), frame=_twelve(served), trace=trace, writer="tests")
    if fault == "record-unread":

        async def unread(*_: Any, **__: Any) -> Any:
            return verdict_of(StoreUnread())

        monkeypatch.setattr(frame_rows, "frame_verdict", unread)
    opened = _KindsServedAs(store, fault)
    monkeypatch.setattr(frame_rows, "get_frame_store", lambda: opened)
    budget = RowBudget(max_rows=_KINDS_BUDGET)
    monkeypatch.setattr(frame_rows, "row_budget", lambda: budget)
    answers = _KindsRefused if fault == "refused-for-now" else _KindsServed
    executor = answers(describe_frame=[_view(_MEMBERS[:12], coverage=["2015", "2022"])])

    set_store(store)
    held = budget.claim(_HELD_ROWS if fault == "no-budget" else 0)
    try:
        result = await run_chart(
            {"frame_ref": DEU, "recipe": "trend", "compare": "financingProvider"}, executor
        )
    finally:
        held.release()
        set_store(None)

    assert "write_component" not in executor.tools()
    refusal = result.refusal or {}
    assert (result.code, refusal["retry_mode"]) == refused
    if refused == _UNCUT:
        assert "give no ranking" in refusal["message"]


async def test_a_chart_reads_its_dataset_frames_record_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trend of twelve providers on a dataset frame whose rows carry no kinds reads
    the frame's mint record once in the call: the check that the frame is still held
    and the kinds read for its cut, which sends one `get_data` call, share it."""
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
            rolling=RollingCards(replay=None),
        )
    finally:
        set_store(None)

    assert asked == [(DEU["spec_id"], DEU["content_version"])]
    assert executor.tools().count("get_data") == 1


@pytest.mark.parametrize(("shape", "offered"), [("dataset", True), ("derived", False)])
async def test_a_show_over_the_cap_offers_a_cut_only_where_kinds_can_be_read(
    monkeypatch: pytest.MonkeyPatch, shape: str, offered: bool
) -> None:
    """A trend whose `show` names ten providers, more than it draws, is refused
    `show_over_cap`. Leaving `show` out cuts the providers by their kinds, so the
    refusal offers it on a dataset frame, whose kinds can be read, and not on a derived
    frame whose view lists no kind column, which reads none. No kinds are read."""
    frame = _kind_surfaces(monkeypatch, shape)
    executor = _Answers(describe_frame=[_view(_MEMBERS[:12], coverage=["2015", "2022"])])

    result = await run_chart(
        {
            "frame_ref": frame,
            "recipe": "trend",
            "compare": "financingProvider",
            "show": _MEMBERS[:10],
        },
        executor,
    )

    assert result.code == "show_over_cap"
    assert ("leave show out" in (result.refusal or {})["message"]) is offered
    assert executor.tools() == ["describe_frame"]


def test_a_cards_warnings_are_those_a_model_reads_under_their_codes() -> None:
    envelope = {
        "provenance": {
            "warnings": [
                {"kind": "provisional", "detail": "Harness only.", "code": "revision_unavailable"},
                {"kind": "coverage_gap", "detail": "Read.", "code": "date_coverage_partial"},
                {"kind": "coverage_gap", "detail": "No code."},
            ]
        }
    }

    warnings = chart.card_warnings({RESOLVED_PAYLOAD_META_KEY: envelope})

    assert [(w.code, w.detail) for w in warnings] == [
        ("date_coverage_partial", "Read."),
        ("coverage_gap", "No code."),
    ]


_STEP_ID = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"


def _unframed(member: str) -> dict[str, Any]:
    """The `member` fixture revision whose one input lacks its content_version, so its
    provenance names no whole frame pair."""
    envelope = resolved_revision(member)
    envelope["provenance"]["inputs"] = [{"spec_id": envelope["provenance"]["inputs"][0]["spec_id"]}]
    return envelope


_STEP_TOKEN = "cmw_Su0XPAJuAnbLHSi2OA4haA"


@pytest.mark.parametrize(
    ("views", "imaged", "state"),
    [
        pytest.param(ViewSupport.DECLARED, False, STEP_NOT_SHOWN, id="views"),
        pytest.param(ViewSupport.UNDECLARED, True, STEP_NOT_SHOWN, id="png"),
        pytest.param(
            ViewSupport.UNKNOWN,
            False,
            STEP_NOT_SHOWN,
            id="unknown",
        ),
        pytest.param(
            ViewSupport.UNDECLARED,
            False,
            STEP_NO_VIEW,
            id="no-image",
        ),
        pytest.param(ViewSupport.UNDECLARED, False, STEP_NO_VIEW_ROWS, id="table-framed"),
        pytest.param(ViewSupport.UNDECLARED, False, STEP_NO_VIEW_TABLE, id="table-unframed"),
    ],
)
@pytest.mark.parametrize(
    ("action", "token"), [("create", _STEP_TOKEN), ("revise", None), ("unchanged", None)]
)
# The members `chart`'s recipes make.
@pytest.mark.parametrize(
    "kind", [KIND_WORDS[member] for member in ("line_chart", "bar_chart", "table", "stat_card")]
)
@pytest.mark.parametrize(
    "shown", ["disbursements for Ethiopia, 2015 to 2024", "x " * 200], ids=["short", "long"]
)
def test_a_chart_step_line_keeps_its_handles_and_clause_whole(
    views: ViewSupport,
    imaged: bool,
    state: str,
    action: Action,
    token: str | None,
    kind: str,
    shown: str,
) -> None:
    """A step line keeps the first line up to `LEAD_CHARS`, so the step's lead cuts what
    the chart shows and keeps the handles and the clause naming the call that shows it,
    each clause short enough to leave room for what the chart shows."""
    lead = reply_._step_lead(
        kind=kind,
        action=action,
        component_id=_STEP_ID,
        write_token=token,
        tail=f"It shows {shown}.",
        views=views,
        imaged=imaged,
        table=state in (STEP_NO_VIEW_ROWS, STEP_NO_VIEW_TABLE),
        framed=state == STEP_NO_VIEW_ROWS,
    )

    line = steps_run._lead(
        OpResult(
            op=CHART,
            content=[TextContent(type="text", text=lead)],
            component={"component_id": _STEP_ID},
        )
    )

    assert f"component_id=`{_STEP_ID}`" in line
    assert f". {state} It shows" in line or len(shown) > 100
    assert token is None or f"write_token={token}" in line
    assert len(line) <= LEAD_CHARS + len(".")
    # Every head leaves room for a short account of what the chart shows, whole.
    whole = "It shows disbursements for Ethiopia, 2015 to 2024."
    assert (whole in line) is (len(shown) < 100)


_PNG = ImageContent(type="image", data="iVBORw0KGgo=", mime_type="image/png")


@pytest.mark.parametrize(
    ("envelope", "action", "changed", "values"),
    [
        pytest.param(
            resolved_revision("line_chart", revision=2),
            "create",
            (),
            VALUES_HERE_CLAUSE,
            id="summarised",
        ),
        # A table's summary prints its size and its own pointer to export_data with
        # its frame, so the lead adds no clause.
        pytest.param(
            resolved_revision("table", revision=2),
            "create",
            (),
            "",
            id="table",
        ),
        pytest.param(
            resolved_revision("line_chart", revision=2),
            "revise",
            ({"field": "scale", "prior": "linear", "new": "log"},),
            VALUES_FROM_DESCRIBE_CLAUSE,
            id="log-scale-revise",
        ),
        pytest.param(
            resolved_revision("table", revision=2),
            "revise",
            ({"field": "title", "prior": "Old", "new": "New"},),
            ROWS_FROM_EXPORT_CLAUSE,
            id="table-retitle",
        ),
        # A table whose provenance names no whole frame pair: neither its summary nor
        # the lead can name a frame, so the answer names no call for its rows.
        pytest.param(_unframed("table"), "create", (), ROWS_ABSENT_CLAUSE, id="table-unframed"),
        pytest.param(
            _unframed("table"),
            "revise",
            ({"field": "title", "prior": "Old", "new": "New"},),
            ROWS_ABSENT_CLAUSE,
            id="table-unframed-retitle",
        ),
        pytest.param(None, "create", (), VALUES_FROM_DESCRIBE_CLAUSE, id="no-resolved-revision"),
        pytest.param(
            {"component": {"type": "line_chart"}},
            "create",
            (),
            VALUES_FROM_DESCRIBE_CLAUSE,
            id="summary-failed",
        ),
    ],
)
def test_an_unseen_chart_is_told_its_values_only_where_its_answer_prints_them(
    envelope: dict[str, Any] | None,
    action: Action,
    changed: tuple[dict[str, Any], ...],
    values: str,
) -> None:
    """On a client that draws no views and with no image attached, the answer says the
    user does not see the chart, then where its values are: in the answer where it
    summarises them; for a table, whose summary prints none, through export_data, with
    its frame named where no summary names it; else from describe."""
    text = reply_.reply_text(
        envelope=envelope,
        action=action,
        views=ViewSupport.UNDECLARED,
        component_id=_STEP_ID,
        revision=2,
        changed=changed,
    )

    lines = text.splitlines()
    lead, *rest = lines
    assert lead.endswith(f"{NO_SHOW_CLAUSE} {values}".rstrip()), lead
    # A create's summary follows the lead; an unframed table's retitle has none.
    summarised = values not in (VALUES_FROM_DESCRIBE_CLAUSE, ROWS_ABSENT_CLAUSE)
    assert bool(rest) is (summarised or (values == ROWS_ABSENT_CLAUSE and action == "create"))
    # A table's answer points to export_data once and names each frame once, whether
    # its summary or its lead carries them, and names neither where it has no frame.
    if envelope is not None and envelope["component"]["type"] == "table":
        framed = values != ROWS_ABSENT_CLAUSE
        assert len([line for line in lines if line.startswith("Frame: ")]) == int(framed)
        assert text.count("export_data") == int(framed)
        assert "describe" not in text
    assert (VALUES_HERE_CLAUSE in text) is (values == VALUES_HERE_CLAUSE)
    if values == ROWS_FROM_EXPORT_CLAUSE:
        assert envelope is not None
        (frame,) = envelope["provenance"]["inputs"]
        assert rest[0] == (
            f"Frame: spec_id={frame['spec_id']}, content_version={frame['content_version']}"
        )


@pytest.mark.parametrize(
    ("envelope", "state", "framed"),
    [
        pytest.param(resolved_revision("table"), STEP_NO_VIEW_ROWS, True, id="framed"),
        pytest.param(_unframed("table"), STEP_NO_VIEW_TABLE, False, id="unframed"),
    ],
)
def test_a_table_step_names_export_data_only_where_its_answer_names_a_frame(
    envelope: dict[str, Any], state: str, framed: bool
) -> None:
    """A table step on a client that draws no views names export_data for its rows only
    where its answer names a frame for it to take; else it says its rows are not there."""
    text = reply_.reply_text(
        envelope=envelope,
        action="create",
        views=ViewSupport.UNDECLARED,
        component_id=_STEP_ID,
        revision=1,
        write_token=_STEP_TOKEN,
        step=True,
    )

    assert state in text.splitlines()[0]
    assert ("export_data" in text) is framed
    assert ("Frame: " in text) is framed
    assert "describe" not in text


@pytest.mark.parametrize("views", list(ViewSupport))
@pytest.mark.parametrize(
    "envelope",
    [resolved_revision("line_chart"), {"component": {"type": "line_chart"}}, None],
    ids=["summarised", "summary-failed", "no-resolved-revision"],
)
def test_a_create_names_its_token_with_the_warning_to_keep_it_out_of_replies(
    envelope: dict[str, Any] | None, views: ViewSupport
) -> None:
    """Anyone who sees a write token can revise its chart, so every create's first line
    names it beside `TOKEN_CLAUSE`."""
    text = reply_.reply_text(
        envelope=envelope,
        action="create",
        views=views,
        component_id=_STEP_ID,
        revision=1,
        write_token=_STEP_TOKEN,
    )

    lead = text.splitlines()[0]
    assert f"write_token={_STEP_TOKEN}" in lead
    assert reply_.TOKEN_CLAUSE in lead


def _log_axis(member: str) -> dict[str, Any]:
    """The `member` fixture revision with its value axis on a log scale."""
    envelope = resolved_revision(member)
    envelope["component"]["y_axis"]["scale"] = "log"
    return envelope


def _many_series() -> dict[str, Any]:
    """The line chart fixture with nine series, one past what an image draws."""
    envelope = resolved_revision("line_chart")
    (series,) = envelope["component"]["series"]
    envelope["component"]["series"] = [
        series | {"id": f"{series['id']}_{index}", "label": f"Place {index}"} for index in range(9)
    ]
    return envelope


@pytest.mark.parametrize(
    ("envelope", "imaged", "attached"),
    [
        pytest.param(resolved_revision("line_chart"), True, True, id="line-chart"),
        pytest.param(resolved_revision("bar_chart"), True, True, id="bar-chart"),
        # The render overran its time or met a dead worker, so no PNG came.
        pytest.param(resolved_revision("line_chart"), True, False, id="render-failed"),
        pytest.param(_log_axis("line_chart"), False, False, id="log-axis"),
        pytest.param(_many_series(), False, False, id="past-the-image-limits"),
        pytest.param(resolved_revision("table"), False, False, id="table"),
        pytest.param(resolved_revision("stat_card"), False, False, id="headline"),
    ],
)
async def test_a_client_that_draws_no_views_is_promised_a_show_only_where_an_image_comes(
    monkeypatch: pytest.MonkeyPatch, envelope: dict[str, Any], imaged: bool, attached: bool
) -> None:
    """On a client that declares no views, a step names the call that shows the chart
    only where presentation-mcp makes an image of it; else it names describe for its
    values. The call answers with the PNG where one comes, and otherwise, a failed
    render included, says the user does not see the chart."""
    monkeypatch.setattr(chart, "current_view_support", lambda: ViewSupport.UNDECLARED)
    resolved = {RESOLVED_PAYLOAD_META_KEY: envelope}
    reply = {COMPONENT_REPLY_META_KEY: {"component_id": _STEP_ID, "write_token": _STEP_TOKEN}}
    written = OpResult(op="write_component", content=[], meta={**resolved, **reply})

    step = answer_text(written, action="create", views=ViewSupport.UNDECLARED, step=True)

    described = _described(_STEP_ID, DEU_TREND)
    assert (chart_svg(envelope) is not None) is imaged
    png = [_PNG] if attached else []
    replay = _Replay(
        {
            _key(
                "describe_component", {"component_id": _STEP_ID, "include_projection": "none"}
            ): described,
            _key(
                "describe_component",
                {"component_id": _STEP_ID, "revision": 1, "attach_image": True},
            ): ToolResult(
                content=[*described.content, *png], meta={**(described.meta or {}), **resolved}
            ),
        }
    )
    shown = await run_chart({"component_id": _STEP_ID, "write_token": _STEP_TOKEN}, replay)

    first = step.splitlines()[0]
    no_view = STEP_NO_VIEW_ROWS if envelope["component"]["type"] == "table" else STEP_NO_VIEW
    assert (STEP_NOT_SHOWN in first) is imaged
    assert (no_view in first) is not imaged
    assert shown.ok, shown.text
    assert [b for b in shown.content if isinstance(b, ImageContent)] == png
    lead = shown.text.splitlines()[0]
    assert ("attached as a PNG" in lead) is attached
    assert (NO_SHOW_CLAUSE in lead) is not attached


@pytest.mark.parametrize(
    ("views", "lead", "image", "clause"),
    [
        pytest.param(
            ViewSupport.UNDECLARED,
            "unchanged and attached as a PNG",
            True,
            STEP_NOT_SHOWN,
            id="png",
        ),
        pytest.param(
            ViewSupport.DECLARED,
            "unchanged and drawn for the user",
            False,
            STEP_NOT_SHOWN,
            id="view",
        ),
        # A client whose capabilities the server cannot see gets the view and no image,
        # so the step promises a show only where the client draws views.
        pytest.param(ViewSupport.UNKNOWN, "unchanged", False, STEP_NOT_SHOWN, id="unknown"),
    ],
)
async def test_the_call_a_chart_step_names_shows_the_stored_chart(
    monkeypatch: pytest.MonkeyPatch, views: ViewSupport, lead: str, image: bool, clause: str
) -> None:
    """The step clause names chart with the component_id and write_token alone; that call
    asks presentation-mcp for the stored chart with its image, and answers with the PNG
    presentation-mcp attaches for a client that draws no views, or with the view shell
    and pin for one that does, saying which."""
    monkeypatch.setattr(chart, "current_view_support", lambda: views)
    shown = {} if image else {VIEW_SHELL_META_KEY: {"$prefab": "shell"}}
    reply = {COMPONENT_REPLY_META_KEY: {"component_id": _STEP_ID, "write_token": _STEP_TOKEN}}
    resolved = {RESOLVED_PAYLOAD_META_KEY: resolved_revision("line_chart")}
    written = OpResult(op="write_component", content=[], meta={**resolved, **reply})
    text = answer_text(written, action="create", views=views, step=True)
    component = re.search(r"component_id=`(cmp_[\w-]+)`", text)
    token = re.search(r"write_token=(cmw_[\w-]+)", text)
    assert component is not None and token is not None, text
    named = {"component_id": component[1], "write_token": token[1]}
    described = _described(_STEP_ID, DEU_TREND)
    replay = _Replay(
        {
            _key(
                "describe_component", {"component_id": _STEP_ID, "include_projection": "none"}
            ): described,
            _key(
                "describe_component",
                {"component_id": _STEP_ID, "revision": 1, "attach_image": True},
            ): ToolResult(
                content=[*described.content, *([_PNG] if image else [])],
                meta={**(described.meta or {}), **_RESOLVED, **shown},
            ),
        }
    )

    result = await run_chart(named, replay)

    assert clause in text.splitlines()[0]
    assert named == {"component_id": _STEP_ID, "write_token": _STEP_TOKEN}
    assert result.ok, result.text
    assert replay.sent("write_component") == []
    assert result.text.splitlines()[0].startswith(f"Line chart {lead} (component_id=")
    assert (UNKNOWN_CLIENT_CLAUSE in result.text) is (views is ViewSupport.UNKNOWN)
    assert [b for b in result.content if isinstance(b, ImageContent)] == ([_PNG] if image else [])
    assert (VIEW_SHELL_META_KEY in (result.meta or {})) is not image
    assert (result.meta or {})[COMPONENT_META_KEY] == {"component_id": _STEP_ID, "revision": 1}
