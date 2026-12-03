"""`chart` and `describe` on `/mcp` (`harness.public_mcp.chart`, `harness.public_mcp.describe`).

The chart cases replay recorded dfo replies: `fixtures/public_mcp_chart_replies.json` holds
the `describe_frame`, `rank` and `write_component` replies deployed dev's analysis and
presentation tools gave
to charts of Ethiopia's and Kenya's ODA, keyed by tool and arguments. A call with no recording
fails the test, so a changed expansion shows as the call it now sends.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from analysis_mcp.runner_client import DerivedUnread
from common.call_limit import CallDeadline, use_call_deadline
from common.caller import MCP_SURFACE
from common.echoed_text import MAX_LABEL_CHARS
from common.materialisation import (
    DEFAULT_MINT_OPTIONS,
    FrameGone,
    FrameIntegrityError,
    FrameNotNamed,
    FrameRef,
    FrameRevoked,
    InMemoryMaterialisationStore,
    MintRecord,
    holder,
    lookups_for_call,
    read_mint_record,
    set_store,
)
from common.move_facts import MoveFacts
from common.next_moves import MOVES_META_KEY
from common.refusal import RetryMode
from common.refusal_result import refusal_result
from data_mcp import client_holder
from data_mcp.deadline import current_call_budget
from data_mcp.definition_store import DefinitionStoreUnavailable, StoredDefinition
from data_mcp.definition_store import set_store as set_definition_store
from data_mcp.definition_store.identity import IdentityMismatch
from dfo_frame_grammar import Frame
from fastmcp import Client
from fastmcp.tools.base import ToolResult
from harness import combined_mcp, rolling_cards
from harness.chart_binding import FrameColumns, chart_draws, frame_latest_shared_period
from harness.chart_intent import ChartRequest, cut_dimension
from harness.combined_mcp import CHILDREN, build_combined_mcp
from harness.mcp_client import McpExecutor
from harness.public_mcp import chart
from harness.public_mcp.catalogue import CHART, DESCRIBE_SCHEMA, Catalogue, read_catalogue
from harness.public_mcp.chart import (
    CAPS,
    ChartTool,
    FrameView,
    _is_latest,
    chart_handler,
    run_chart,
)
from harness.public_mcp.describe import DescribeTool, describe_ref
from harness.public_mcp.macros import stated_facts
from harness.public_mcp.ops import (
    OpResult,
    op_result,
    public_refusal,
    refused_op,
    verb_handler,
)
from harness.public_mcp.refusals import UNMAPPED
from harness.public_mcp.steps import STEPS_META_KEY, RunStepsTool, run_steps
from harness.public_parent import (
    _ExternalCallBudget,
    external_deadline_s,
    public_tool,
    shape_result,
)
from harness.rolling_cards import RollingCards, holds_relative_period
from harness.settings import Settings
from harness.tool_contracts import HarnessCode, harness_refusal
from mcp.types import TextContent
from presentation_mcp.platform_contract import RESOLVED_PAYLOAD_META_KEY
from presentation_mcp.server import APP_META, _write_result

from . import drawn_cards
from .replay_support import REPORTERS, STAT_VAR
from .test_chart_binding import COVERAGES
from .test_recipe_replay import Scene
from .test_rolling_cards import Platform, Replays, one_reporter_ahead

TOKEN = "test-token"
_FIXTURES = Path(__file__).parent / "fixtures"
_REPLIES = json.loads((_FIXTURES / "public_mcp_chart_replies.json").read_text())
# presentation-mcp's recorded `describe_component` result, whose shape a stored chart's
# read takes here.
_DESCRIBED = json.loads(
    (
        Path(__file__).resolve().parents[2]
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
_HANDLE = re.compile(r"spec_id=((?:spec|ops)_[0-9a-f]+), content_version=((?:cv|ocv)_[0-9a-f]+)")


def _key(tool: str, arguments: Mapping[str, Any]) -> str:
    return tool + json.dumps(arguments, sort_keys=True)


def _described(component_id: str, stored_intent: Mapping[str, Any]) -> ToolResult:
    """presentation-mcp's recorded `describe_component` result, naming `component_id`
    and holding `stored_intent`."""
    content = []
    for block in _DESCRIBED["content"]:
        text = block["text"]
        if text.startswith("{"):
            body = json.loads(text)
            text = json.dumps(
                {**body, "component_id": component_id, "stored_intent": stored_intent}
            )
        content.append(TextContent(type="text", text=text))
    return ToolResult(content=content)


# The resolved revision a stored card's write reply carries, which the chart requires.
_RESOLVED = {RESOLVED_PAYLOAD_META_KEY: {"component": {"type": "line_chart"}}}


def _written(component_id: str, token: str) -> ToolResult:
    """A create's reply in `write_component`'s shape: projection, payload, token."""
    return ToolResult(
        content=[
            TextContent(type="text", text=f"Bar chart (`{component_id}`, revision 1)."),
            TextContent(type="text", text=json.dumps({"component_id": component_id})),
            TextContent(type="text", text=f"write_token: {token}"),
        ],
        meta=_RESOLVED,
    )


class _Replay:
    """An executor answering each call from the recorded replies, and from `extra`.

    The recordings come from `/mcp/`, whose parent strips the moves `_meta` a child
    writes and renders the frame into the digest's text, and records no verb's
    `structuredContent`. A recorded success carries its frame again, read from that
    text, in its moves `_meta` and, for a verb, as its `structuredContent`'s pair, as
    the child in process writes them.
    """

    def __init__(
        self, extra: Mapping[str, ToolResult] | None = None, *, full_writes: bool = False
    ) -> None:
        # Whether each write must ask for the full projection, as a `run_steps` chart
        # step's does; the recordings were taken without it.
        self.full_writes = full_writes
        self.replies: dict[str, ToolResult] = dict(extra or {})
        for reply in _REPLIES:
            text = "\n".join(block["text"] for block in reply["content"])
            meta, structured = None, reply["structured"]
            if not reply["is_error"] and (found := _HANDLE.findall(text)):
                spec_id, content_version = found[-1]
                frame = {"spec_id": spec_id, "content_version": content_version}
                meta = {MOVES_META_KEY: {"frame_ref": frame, "moves": []}}
                structured = structured or frame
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

    def alias(self, tool: str, arguments: Mapping[str, Any], *, as_: Mapping[str, Any]) -> None:
        """Answer `arguments` with the reply recorded for `as_`."""
        self.replies[_key(tool, arguments)] = self.replies[_key(tool, as_)]

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        if self.full_writes and tool == "write_component":
            assert arguments.get("include_projection") == "full"
            arguments = {k: v for k, v in arguments.items() if k != "include_projection"}
        reply = self.replies.get(_key(tool, arguments))
        if reply is None:
            raise AssertionError(f"no recorded reply to {tool} {json.dumps(arguments)}")
        return op_result(tool, reply)

    def sent(self, tool: str) -> list[dict[str, Any]]:
        return [arguments for name, arguments in self.calls if name == tool]


# ----------------------------------------------------------------------------
# Creating


async def test_a_ranked_bar_draws_every_member_of_a_ranked_result() -> None:
    replay = _Replay()

    result = await run_chart(
        {"frame_ref": TOP_FIVE, "recipe": "ranked_bar", "title": "Top five donors to Ethiopia"},
        replay,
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
        "chart: trend as line_chart, one series; component_id=cmp_01M8EA9K7RHSEMB9KP4AMG1RE1, "
        "write_token=cmw_Su0XPAJuAnbLHSi2OA4haA."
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
    """A trend under its cap needs no comparison, so `chart` reads the frame's mint record
    for its verdict and no snapshot manifest, though its facts source would read one."""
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
        result = await run_chart(DEU_TREND_ARGS, _Replay(), facts_of=stated_facts)
    finally:
        client_holder.set_client(None)
        set_store(None)

    assert result.ok, result.text
    assert snapshot.paths == []


def _facts(*calls: dict[str, Any]) -> MoveFacts:
    return MoveFacts.model_validate({"version": 2, "calls": list(calls)})


def _stated_rank(
    *, aggregation: str | None, code: str | None = None, rank_by: Any = ("financingProvider",)
) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "rank_by": list(rank_by) if isinstance(rank_by, tuple) else rank_by,
        "window_start": "2022",
        "window_end": "2022",
    }
    if aggregation is not None:
        arguments["aggregation"] = aggregation
    return {"verb": "rank", "arguments": arguments, "code": code}


_DONORS = ["financingProvider"]
# The window of the recorded rank replies, whichever period a rank asks at.
_AT_LATEST = {"rank_by": _DONORS, "window_start": LATEST, "window_end": LATEST}
_AT_COVERAGE_END = {"rank_by": _DONORS, "window_start": "2022", "window_end": "2022"}


@pytest.mark.parametrize(
    ("facts", "window", "sent"),
    [
        pytest.param(
            _facts(_stated_rank(aggregation="sum")),
            None,
            _stated_rank(aggregation="sum")["arguments"],
            id="stated-sum-at-its-own-end",
        ),
        pytest.param(
            _facts(_stated_rank(aggregation="sum", rank_by="financingProvider")),
            None,
            _stated_rank(aggregation="sum", rank_by="financingProvider")["arguments"],
            id="stated-sum-over-a-string-rank-by",
        ),
        pytest.param(None, None, _AT_COVERAGE_END, id="no-facts"),
        pytest.param(
            _facts(_stated_rank(aggregation=None)),
            None,
            _stated_rank(aggregation=None)["arguments"],
            id="stated-rank-no-sum",
        ),
        pytest.param(
            _facts(_stated_rank(aggregation="sum", code="rank_ties")),
            None,
            _AT_COVERAGE_END,
            id="stated-refusal",
        ),
        pytest.param(
            _facts(_stated_rank(aggregation="sum")),
            {"end": "2021"},
            {"rank_by": _DONORS, "window_start": "2021", "window_end": "2021"},
            id="named-end-outside-the-stated-window-no-sum",
        ),
    ],
)
async def test_a_trend_over_its_cap_draws_the_largest_summed_only_as_the_facts_state(
    facts: MoveFacts | None, window: dict[str, Any] | None, sent: dict[str, Any]
) -> None:
    """Kenya's 117 donors over 2015-2022 draw as the 8 largest at the window's end. With no
    window the rank is placed at a concrete period, a stated rank's own end or else the
    frame's coverage end, and states `aggregation` only when that stated rank runs with one
    for exactly the year it ranks."""
    recorded = {
        "frame_ref": KEN_ALL,
        "rank_by": _DONORS,
        "aggregation": "sum",
        "window_start": LATEST,
        "window_end": LATEST,
        "limit": 8,
    }
    expected = {"frame_ref": KEN_ALL, **sent, "limit": 8}
    replay = _Replay()
    replay.alias("rank", expected, as_=recorded)
    asked: list[Mapping[str, str]] = []

    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | None:
        asked.append(frame)
        return facts

    arguments: dict[str, Any] = {"frame_ref": KEN_ALL, "recipe": "trend", "compare": "donor"}
    if window is not None:
        arguments["window"] = window
        [drawn] = [
            reply["arguments"]
            for reply in _REPLIES
            if reply["tool"] == "write_component"
            and reply["arguments"]["intent"].get("frame_ref") == KEN_ALL
        ]
        replay.alias(
            "write_component", {"intent": {**drawn["intent"], "window": window}}, as_=drawn
        )
    result = await run_chart(arguments, replay, facts_of=facts_of)

    assert result.ok, result.text
    assert asked == [KEN_ALL]
    assert replay.sent("rank") == [expected]
    [write] = replay.sent("write_component")
    assert len(write["intent"]["select"]["financingProvider"]) == 8
    assert "Drew the 8 largest of 117 financingProvider" in result.text
    assert result.expansion == ("rank", "write_component")


class _Donors:
    """An executor over a frame of 30 donors covering `coverage`: a `describe_frame` of
    any frame lists the donors, a `rank` returns `TOP_FIVE`, a write succeeds."""

    def __init__(self, coverage: tuple[str, str]) -> None:
        self.coverage = coverage
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        if tool == "describe_frame":
            donors = [f"country/D{i:02d}" for i in range(30)]
            view = {
                "dimensions": [{"name": "donor", "values": donors, "total_count": 30}],
                "coverage": list(self.coverage),
                "series_count": 30,
            }
            return OpResult(op=tool, content=[TextContent(type="text", text=json.dumps(view))])
        if tool == "rank":
            return OpResult(op=tool, content=[], frame_ref=TOP_FIVE)
        return OpResult(op=tool, content=[TextContent(type="text", text="written")], meta=_RESOLVED)


class _Leaders:
    """An executor over a frame of `count` donors covering 2015-2023, 2023 partial, whose
    largest differ by year: a `rank` at 2022 returns the 2022 leaders, any other rank the
    2023 leaders, and a write succeeds."""

    def __init__(self, count: int) -> None:
        self.donors = [f"country/D{i:02d}" for i in range(count)]
        self.leaders = {"2022": self.donors[:5], "latest": self.donors[-5:]}
        self.frames = {
            year: {"spec_id": f"ops_{digit * 32}", "content_version": f"ocv_{digit * 32}"}
            for year, digit in (("2022", "a"), ("latest", "b"))
        }
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        self.calls.append((tool, dict(arguments)))
        if tool == "rank":
            year = "2022" if arguments.get("window_end") == "2022" else "latest"
            return OpResult(op=tool, content=[], frame_ref=self.frames[year])
        if tool == "describe_frame":
            ranked = [y for y, f in self.frames.items() if f == arguments.get("frame_ref")]
            values = self.leaders[ranked[0]] if ranked else self.donors
            view = {
                "dimensions": [
                    {"name": "financingProvider", "values": values, "total_count": len(values)}
                ],
                "coverage": ["2015", "2023"],
                "series_count": len(values),
            }
            return OpResult(op=tool, content=[TextContent(type="text", text=json.dumps(view))])
        return OpResult(op=tool, content=[TextContent(type="text", text="written")], meta=_RESOLVED)

    def sent(self, tool: str) -> list[dict[str, Any]]:
        return [arguments for name, arguments in self.calls if name == tool]


@pytest.mark.parametrize(
    ("window", "at", "leaders"),
    [
        pytest.param(None, "2022", "2022", id="default-last-complete-year"),
    ],
)
async def test_a_ranked_bar_draws_the_period_its_members_were_ranked_at(
    window: dict[str, Any] | None, at: Any, leaders: str
) -> None:
    """With more donors than a ranked bar draws, the rank that picks them and the bars
    drawn name one period: by default the last complete year the facts' rank states,
    2022, though 2023's leaders differ."""
    cap = CAPS["ranked_bar"]
    executor = _Leaders(cap + 1)

    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | None:
        return _facts(_stated_rank(aggregation="sum"))

    arguments: dict[str, Any] = {"frame_ref": DEU, "recipe": "ranked_bar"}
    if window is not None:
        arguments["window"] = window
    result = await run_chart(arguments, executor, facts_of=facts_of)

    assert result.ok, result.text
    [rank] = executor.sent("rank")
    assert (rank["window_start"], rank["window_end"]) == (at, at)
    [write] = executor.sent("write_component")
    assert write["intent"]["window"]["end"] == at
    assert write["intent"]["select"] == {"financingProvider": executor.leaders[leaders]}
    named = "2022" if at == "2022" else "the latest period"
    assert f"Drew the {cap} largest of {cap + 1} financingProvider at {named}." in result.text


@pytest.mark.parametrize(
    ("recipe", "window", "refused", "year_stated", "pinned"),
    [
        pytest.param(
            "ranked_bar", {"end": LATEST}, True, True, None, id="ranked-bar-to-the-latest"
        ),
        pytest.param(
            "trend",
            {"start": {**LATEST, "offset": -3}, "end": LATEST},
            True,
            True,
            None,
            id="trend",
        ),
        pytest.param(
            "trend", {"start": "2019", "end": "2022"}, False, True, None, id="trend-fixed"
        ),
        pytest.param("ranked_bar", None, False, True, "2022", id="ranked-bar-pinned-at-complete"),
        pytest.param(
            "ranked_bar", None, False, False, "2023", id="ranked-bar-pinned-at-coverage-end"
        ),
    ],
)
async def test_a_chart_counting_its_periods_from_the_latest_data_is_not_cut_to_a_pick(
    recipe: str, window: dict[str, Any] | None, refused: bool, year_stated: bool, pinned: str | None
) -> None:
    """As Studio's `latest_periods` does (`pick_is_unfollowed`): a chart over the cap whose
    caller states a window counted from the latest data, on a frame that does not roll, is
    refused `show_over_cap` with no rank, since a list of the largest values picked today
    would not follow it. A ranked bar with no window is placed at a concrete period, as
    Studio pins its cut (`harness.chart_intent.decide`): the one the facts say is complete, else the
    frame's coverage end, 2023, so it is cut and drawn there. Periods stated as years leave
    it cut as before."""
    executor = _Leaders(CAPS[recipe] + 1)

    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | None:
        return _facts(_stated_rank(aggregation="sum")) if year_stated else None

    arguments: dict[str, Any] = {
        "frame_ref": DEU,
        "recipe": recipe,
        "compare": "financingProvider",
    }
    if window is not None:
        arguments["window"] = window

    result = await run_chart(arguments, executor, facts_of=facts_of)

    if refused:
        assert result.refusal is not None
        assert result.refusal["code"] == "show_over_cap"
        assert executor.sent("rank") == []
        assert executor.sent("write_component") == []
    else:
        assert result.ok, result.text
        assert len(executor.sent("rank")) == 1
        if pinned is not None:
            [write] = executor.sent("write_component")
            assert write["intent"]["window"] == {"start": pinned, "end": pinned}


@pytest.mark.parametrize(
    ("coverage", "window", "period", "moves", "change"),
    [
        pytest.param(("2015", "2023"), None, "2022", False, True, id="year-pinned"),
        pytest.param(("2015", "2023"), None, None, True, True, id="no-period-defaults-to-latest"),
        pytest.param(
            ("2015", "2023"),
            {"start": {"anchor": "latest", "offset": -3}, "end": {"anchor": "latest"}},
            "2022",
            True,
            True,
            id="caller-relative",
        ),
        pytest.param(
            ("2015-Q1", "2023-Q2"), None, "2022-Q1", False, True, id="quarter-pinned-at-q1"
        ),
        pytest.param(
            ("2015-Q1", "2023-Q2"), None, "2022-Q3", False, True, id="quarter-pinned-at-q3"
        ),
        pytest.param(("2015/2022", "2015/2022"), None, None, False, False, id="one-span"),
    ],
)
def test_a_headline_is_judged_moving_by_the_periods_its_intent_states(
    coverage: tuple[str, str], window: Any, period: Any, moves: bool, change: bool
) -> None:
    """The periods a headline states are its `window` and `change.basis`
    (`period_members`), and `holds_relative_period` judges those, the rule Studio's cards are
    held to. A pinned year or quarter holds a percent change, at the first quarter of a year
    as at the third; a one-span frame states no period; a caller's relative window or a
    default against the latest period moves."""
    view = FrameView(frame=DEU, dimensions={}, coverage=coverage, series_count=None)

    members = chart.period_members(
        view, recipe="headline", compare="reporter", window=window, period=period
    )

    assert holds_relative_period(members) is moves
    assert ("change" in members) is change


async def test_a_headline_over_the_cap_on_a_one_span_frame_is_cut_and_a_relative_window_is_not() -> (
    None
):
    """The intent a one-span headline compiles states no period, so its cut holds and it is
    drawn: no window, no change. The same headline with a window the caller counts back from
    the latest moves, and is refused `show_over_cap` before any rank."""
    coverage = ["2015/2022", "2015/2022"]
    ranked = ToolResult(content=[TextContent(type="text", text="rank")], structured_content=_RANKED)
    executor = _Answers(
        describe_frame=[
            _view(_MEMBERS[:30], coverage=coverage),
            _view(_MEMBERS[20:21], coverage=coverage),
        ],
        rank=[ranked],
        write_component=[_WROTE],
    )
    arguments = {"frame_ref": DEU, "recipe": "headline", "compare": "financingProvider"}

    drawn = await run_chart(arguments, executor)

    assert drawn.ok, drawn.text
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert "window" not in write["intent"]
    assert "change" not in write["intent"]

    refused_executor = _Answers(describe_frame=[_view(_MEMBERS[:30], coverage=coverage)])
    refused = await run_chart(
        {**arguments, "window": {"start": {**LATEST, "offset": -1}, "end": LATEST}},
        refused_executor,
    )

    assert refused.refusal is not None
    assert refused.refusal["code"] == "show_over_cap"
    assert refused_executor.tools() == ["describe_frame"]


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
            TextContent(type="text", text="Table (`cmp_01M8EA9K7RHSEMB9KP4AMG1RE1`, revision 1)."),
            TextContent(
                type="text", text=json.dumps({"component_id": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"})
            ),
            TextContent(type="text", text=f"write_token: {token}"),
        ]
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


async def test_a_headline_with_no_period_before_it_in_the_frame_is_drawn_alone() -> None:
    """A headline cut at the first period of a frame has none to step back to, so it draws
    that period alone and asks for no change."""
    view = FrameView(frame=DEU, dimensions={}, coverage=("2023", "2023"), series_count=None)

    members = chart.period_members(
        view, recipe="headline", compare="reporter", window=None, period="2023"
    )

    assert members == {"window": {"start": "2023", "end": "2023"}}


async def test_a_headline_on_a_daily_frame_is_drawn_at_the_period_it_was_cut_at() -> None:
    """`_previous_period` steps back a year, quarter or month only. A headline cut at a
    daily period falls back to a window of that one period, concrete, so the pick it was cut
    by is not judged to move and no change is asked of one period."""
    daily = ("2023-01-01", "2023-06-30")
    view = FrameView(frame=DEU, dimensions={}, coverage=daily, series_count=None)

    members = chart.period_members(
        view, recipe="headline", compare="reporter", window=None, period="2023-06-30"
    )

    assert members == {"window": {"start": "2023-06-30", "end": "2023-06-30"}}
    assert holds_relative_period(members) is False


def _ranking_refused() -> ToolResult:
    return refusal_result(
        code="rank_ties",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message="rank refused.",
        fix={},
    )


async def test_a_ranked_bar_under_its_cap_draws_every_value_at_the_compared_period() -> None:
    """Four donors fit a ranked bar, so it draws all four, calls no `rank`, which could
    only refuse a chart that draws, at the period the facts' rank
    states, 2022."""
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2023"])],
        rank=[_ranking_refused()],
        write_component=[_WROTE],
    )

    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | None:
        return _facts(_stated_rank(aggregation="sum"))

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "ranked_bar"}, executor, facts_of=facts_of
    )

    assert result.ok, result.refusal
    assert executor.tools() == ["describe_frame", "write_component"]
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"]["select"] == {"financingProvider": _MEMBERS[:4]}
    assert write["intent"]["window"] == {"start": "2022", "end": "2022"}
    assert result.expansion == ("write_component",)


async def test_a_ranked_bar_under_its_cap_names_a_period_other_than_the_latest() -> None:
    """Four providers over 2015-2024, complete through 2022: the bars are drawn at 2022,
    which the answer names, since it is not the latest period."""
    stated = {"verb": "rank", "arguments": {"rank_by": ["financingProvider"]}, "code": None}
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2024"])],
        write_component=[_WROTE],
    )

    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | None:
        return MoveFacts.model_validate(
            {"version": 2, "calls": [stated], "periods": {"complete_through": "2022"}}
        )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "ranked_bar"}, executor, facts_of=facts_of
    )

    assert result.ok, result.refusal
    assert executor.tools() == ["describe_frame", "write_component"]
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"]["window"] == {"start": "2022", "end": "2022"}
    # The answer names that period, since it is not the latest.
    assert "2022" in result.text.splitlines()[0]


@pytest.mark.parametrize(
    ("complete_through", "at", "named"),
    [
        pytest.param("2022", "2022", "2022", id="complete-through-2022"),
        pytest.param(None, "2023", "2023", id="no-complete-period-the-coverage-end"),
    ],
)
async def test_a_stated_rank_with_no_window_is_placed_at_one_period(
    complete_through: str | None, at: Any, named: str
) -> None:
    """A stated rank over donors with no window, over a frame of 2015-2023, ranks, draws
    and names one period: the last the facts say is complete, else the frame's coverage
    end, so the cut is pinned as Studio pins it."""
    cap = CAPS["ranked_bar"]
    executor = _Leaders(cap + 1)
    stated = {"verb": "rank", "arguments": {"rank_by": ["financingProvider"]}, "code": None}

    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | None:
        return MoveFacts.model_validate(
            {"version": 2, "calls": [stated], "periods": {"complete_through": complete_through}}
        )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "ranked_bar"}, executor, facts_of=facts_of
    )

    assert result.ok, result.text
    [rank] = executor.sent("rank")
    assert (rank["window_start"], rank["window_end"]) == (at, at)
    [write] = executor.sent("write_component")
    assert write["intent"]["window"] == {"start": at, "end": at}
    assert result.text.endswith(f"at {named}.\nwritten")


@pytest.mark.parametrize(
    ("recipe", "coverage", "limit"),
    [
        pytest.param("table", ("1900", "2023"), 16, id="table-of-124-periods"),
        pytest.param("table", ("2015", "2023"), 24, id="table-of-9-periods"),
        pytest.param("trend", ("1900", "2023"), 8, id="trend"),
    ],
)
async def test_a_table_draws_no_more_series_than_its_rows_hold_over_the_frames_periods(
    recipe: str, coverage: tuple[str, str], limit: int
) -> None:
    """A table draws at most 2000 rows, so over 124 periods it draws 16 of 30 donors;
    over 9 periods, the 24 any chart draws."""
    executor = _Donors(coverage)

    result = await run_chart({"frame_ref": DEU, "recipe": recipe}, executor)

    assert result.ok, result.text
    [rank] = [arguments for tool, arguments in executor.calls if tool == "rank"]
    assert rank["limit"] == limit
    assert f"Drew the {limit} largest of 30 donor" in result.text


async def test_a_new_chart_without_a_whole_frame_pair_is_refused_before_any_call() -> None:
    replay = _Replay()

    result = await run_chart({"frame_ref": DEU["spec_id"], "recipe": "trend"}, replay)

    assert result.code == "frame_invalid"
    assert replay.calls == []


# ----------------------------------------------------------------------------
# What a chart draws, and a rank that refuses

_MEMBERS = [f"country/C{n:02d}" for n in range(30)]
_RANKED = {"spec_id": "ops_" + "5" * 32, "content_version": "ocv_" + "5" * 32}


def _view(values: list[str], *, coverage: list[str] | None, truncated: bool = False) -> ToolResult:
    """`describe_frame`'s view of a frame of one StatVar over `values` donors."""
    view = {
        "dimensions": [
            {
                "name": "financingProvider",
                "values": values,
                "total_count": len(values) + (10 if truncated else 0),
                "truncated": truncated,
            },
            {"name": "stat_var", "values": [ODA], "total_count": 1},
        ],
        "coverage": coverage,
        "series_count": len(values),
    }
    return ToolResult(content=[TextContent(type="text", text=json.dumps(view))])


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
async def test_a_table_over_any_coverage_ranks_the_most_it_draws(
    coverage: list[str] | None, periods: int | None
) -> None:
    """A table's limit is an integer however the frame states its periods, so a
    coverage of quarters or of mixed grains ranks and draws rather than failing."""
    ranked = ToolResult(content=[TextContent(type="text", text="rank")], structured_content=_RANKED)
    executor = _Answers(
        describe_frame=[_view(_MEMBERS, coverage=coverage), _view(_MEMBERS[:5], coverage=coverage)],
        rank=[ranked],
        write_component=[_WROTE],
    )

    result = await run_chart({"frame_ref": DEU, "recipe": "table"}, executor)

    assert result.ok, result.refusal
    [(_, rank)] = [call for call in executor.calls if call[0] == "rank"]
    assert rank["limit"] == chart_draws(type_="table", view={"coverage": coverage})


@pytest.mark.parametrize(
    ("show", "truncated", "code"),
    [
        pytest.param(_MEMBERS[:9], False, "show_over_cap", id="over-the-cap"),
        pytest.param(["country/ZZZ"], False, "show_not_in_frame", id="outside-the-frame"),
        pytest.param(["country/ZZZ"], True, None, id="outside-a-truncated-listing"),
    ],
)
async def test_a_chart_refuses_a_show_it_cannot_draw_before_writing(
    show: list[str], truncated: bool, code: str | None
) -> None:
    """A trend draws at most its cap of values, each a value of the compare dimension
    the frame holds; a dimension listed only in part cannot be checked, so the write
    judges it."""
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:20], coverage=["2015", "2020"], truncated=truncated)],
        write_component=[_WROTE],
    )

    result = await run_chart({"frame_ref": DEU, "recipe": "trend", "show": show}, executor)

    assert result.code == code
    assert ("write_component" in executor.tools()) is (code is None)
    if code == "show_over_cap":
        assert (result.refusal or {})["fix"] == {"argument": "show", "cap": 8}
    if code == "show_not_in_frame":
        assert (result.refusal or {})["fix"] == {"argument": "show", "values": _MEMBERS[:10]}


@pytest.mark.parametrize("mode", list(RetryMode))
async def test_a_refused_over_cap_rank_keeps_its_retry_mode_unless_the_call_can_be_corrected(
    mode: RetryMode,
) -> None:
    """A rank a caller can correct is answered `chart_rank_refused`, naming `show` and
    the rank's code; a busy or lost rank keeps its own code, retry mode and wait."""
    retry_after_s = 5.0 if mode == RetryMode.RETRY_AFTER_DELAY else None
    refused = refusal_result(
        code="service_unavailable",
        retry_mode=mode,
        message="rank is busy.",
        fix={},
        retry_after_s=retry_after_s,
    )
    executor = _Answers(describe_frame=[_view(_MEMBERS, coverage=["2015", "2020"])], rank=[refused])

    result = await run_chart({"frame_ref": DEU, "recipe": "trend"}, executor)

    envelope = result.refusal or {}
    if mode == RetryMode.CORRECT_AND_RETRY:
        assert (envelope["code"], envelope["retry_mode"]) == ("chart_rank_refused", mode)
        assert envelope["fix"] == {"argument": "show", "cause": "service_unavailable"}
    else:
        assert (envelope["code"], envelope["retry_mode"]) == ("service_unavailable", mode)
        assert envelope.get("retry_after_s") == retry_after_s
    assert executor.tools() == ["describe_frame", "rank"]


async def test_a_frame_presentation_mcp_does_not_hold_keeps_its_own_words_on_a_fixed_year_chart() -> (
    None
):
    """The refusals of an unknown window are the chart's own (`chart_window`), so a
    `frame_unavailable` presentation-mcp answers to a write keeps the words it has always had,
    and advice to state the window's years, which a chart that states years has done."""
    lost = refusal_result(
        code="frame_unavailable",
        retry_mode=RetryMode.CORRECT_AND_RETRY,
        message="gone.",
        fix={},
    )
    executor = _Answers(
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2023"])], write_component=[lost]
    )

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "trend", "window": {"start": "2019", "end": "2022"}}, executor
    )

    assert result.refusal is not None
    assert result.refusal["code"] == "frame_unavailable"
    assert result.refusal["message"] == (
        "A frame chart reads is not held. Call get_data again for the same data, repeat the "
        "steps that made the frame, and pass the frame that returns."
    )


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


@pytest.mark.parametrize(
    ("projection", "read"),
    [(None, {}), ("full", {"include_projection": "full"})],
    ids=["chart-tool", "run-steps-step"],
)
async def test_a_revise_matching_the_stored_chart_writes_nothing(
    projection: str | None, read: dict[str, Any]
) -> None:
    """The answer reads the stored chart again at the revision the first read named, as
    a write would answer, under the same projection, and carries its view and the
    payload naming its revision, so a view draws it, or reads it again."""
    component = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
    described = _described(component, DEU_TREND)
    shell, view_state = {"view": {"type": "Column"}}, {"view_state": {"rows": []}}
    table = TextContent(type="text", text="| year | value |")
    replay = _Replay(
        {
            _key(
                "describe_component", {"component_id": component, "include_projection": "none"}
            ): described,
            _key(
                "describe_component", {"component_id": component, "revision": 1, **read}
            ): ToolResult(
                content=[table, *described.content],
                structured_content=shell,
                meta={**view_state, **_RESOLVED},
            ),
        }
    )

    result = await run_chart(
        {"component_id": component, "write_token": "cmw_x", "title": DEU_TREND["title"]},
        replay,
        projection=projection,
    )

    assert result.ok
    assert replay.sent("write_component") == []
    assert result.expansion == ()
    assert (result.structured_content, result.meta) == (shell, {**view_state, **_RESOLVED})
    assert table.text in result.text
    payloads = [json.loads(b.text) for b in result.content[1:] if b.text.startswith("{")]
    assert [(p["component_id"], p["revision"]) for p in payloads] == [(component, 1)]


async def test_a_revise_matching_a_stored_chart_with_no_resolved_revision_is_withheld() -> None:
    """The no-change answer is the stored chart read again, and a read that carries no
    resolved revision has nothing to draw it from, so the revise refuses
    `resolved_revision_unavailable` with the handle it was called with."""
    component = "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1"
    described = _described(component, DEU_TREND)
    replay = _Replay(
        {
            _key(
                "describe_component", {"component_id": component, "include_projection": "none"}
            ): described,
            _key("describe_component", {"component_id": component, "revision": 1}): described,
        }
    )

    result = await run_chart(
        {"component_id": component, "write_token": "cmw_x" * 3, "title": DEU_TREND["title"]},
        replay,
    )

    assert result.refusal is not None
    assert result.refusal["code"] == HarnessCode.RESOLVED_REVISION_UNAVAILABLE
    assert result.refusal["fix"] == {"component_id": component, "write_token": "cmw_x" * 3}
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
    lead, handles = result.text.splitlines()[:2]
    assert lead.startswith("Created a new component, since a revise cannot change")
    assert f"{old} is unchanged" in lead
    assert handles.endswith(
        "component_id=cmp_01M8EAB14Y15ZC8GF1NZSQNVEJ, write_token=cmw_qAdtkaOkqA7Nutu5nrthKA."
    )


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
    stored: dict[str, Any],
    recipe: str,
    sent: dict[str, Any] | None,
    window: dict[str, Any] | None,
) -> None:
    """A revise works out again every window it does not restate: a ranked bar
    redrawn as a trend over 2015-2022 draws every year, a trend redrawn as a ranked bar
    is drawn at the bar's own period, and a window survives only when the call sends
    it again."""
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
    ("stored", "recipe", "frame", "show", "drawn"),
    [
        pytest.param(
            _HEADLINE, "trend", DEU, None, _MEMBERS[20:28], id="headline-to-trend-draws-the-largest"
        ),
        pytest.param(
            _HEADLINE,
            "headline",
            GBR,
            None,
            _MEMBERS[20],
            id="headline-on-a-new-frame-draws-the-largest",
        ),
        pytest.param(
            _TREND, "table", DEU, None, _MEMBERS[20:28], id="trend-to-table-draws-the-largest"
        ),
        pytest.param(
            _TREND,
            "table",
            DEU,
            _MEMBERS[:5],
            _MEMBERS[:5],
            id="trend-to-table-keeps-a-restated-show",
        ),
    ],
)
async def test_a_new_frame_or_type_derives_its_members_unless_the_call_restates_show(
    stored: dict[str, Any], recipe: str, frame: dict[str, str], show: Any, drawn: Any
) -> None:
    """A revise to a new frame or type works out its members again, as a create does:
    past the cap, the largest at the comparison period, whatever the stored chart drew.
    The stored members survive only when the call sends them again as show."""
    ranked = ToolResult(content=[TextContent(type="text", text="rank")], structured_content=_RANKED)
    largest = _MEMBERS[20:21] if recipe == "headline" else _MEMBERS[20:28]
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[
            _view(_MEMBERS[:30], coverage=["2015", "2022"]),
            _view(largest, coverage=["2015", "2022"]),
        ],
        rank=[ranked],
        write_component=[_written("cmp_2", "cmw_2")],
    )
    arguments: dict[str, Any] = {"component_id": "cmp_1", "write_token": "cmw_1", "recipe": recipe}
    if frame != DEU:
        arguments["frame_ref"] = frame
    if show is not None:
        arguments["show"] = show

    result = await run_chart(arguments, executor)

    assert result.ok, result.refusal
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"]["select"] == {"financingProvider": drawn}
    assert ("rank" in executor.tools()) is (show is None)


class _Revised(_Leaders):
    """`_Leaders`, holding `stored` as the component `cmp_1`."""

    def __init__(self, count: int, stored: Mapping[str, Any]) -> None:
        super().__init__(count)
        self.stored = stored

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool == "describe_component":
            self.calls.append((tool, dict(arguments)))
            return op_result(tool, _described("cmp_1", self.stored))
        return await super().call(tool, arguments)


@pytest.mark.parametrize(
    ("members", "restated"),
    [
        pytest.param("latest", False, id="largest-at-the-old-end"),
        pytest.param("chosen", False, id="chosen-and-not-restated"),
        pytest.param("chosen", True, id="chosen-and-restated"),
    ],
)
async def test_a_window_revise_derives_members_again_unless_show_is_restated(
    members: str, restated: bool
) -> None:
    """A trend of 30 donors draws 8. A revise of its window to end in 2022 works its
    members out again, the largest in 2022 read with one `rank`, whoever chose the
    stored ones; members the call sends again as show are kept."""
    executor = _Revised(30, {})
    drawn = executor.leaders["latest"] if members == "latest" else executor.donors[10:15]
    executor.stored = {
        "type": "line_chart",
        "frame_ref": DEU,
        "select": {"financingProvider": sorted(drawn)},
    }
    window = {"start": "2015", "end": "2022"}
    arguments: dict[str, Any] = {"component_id": "cmp_1", "write_token": "cmw_1", "window": window}
    if restated:
        arguments["show"] = sorted(drawn)

    result = await run_chart(arguments, executor)

    assert result.ok, result.text
    assert [r["window_end"] for r in executor.sent("rank")] == ([] if restated else ["2022"])
    [write] = executor.sent("write_component")
    expected: dict[str, Any] = {"window": window}
    if not restated:
        expected["select"] = {"financingProvider": executor.leaders["2022"]}
    assert write["intent"] == expected


@pytest.mark.parametrize(
    ("sent", "patched"),
    [
        pytest.param(None, {"window": _AT_COVERAGE_END_WINDOW}, id="derived-again"),
        pytest.param(_YEARS, {}, id="restated"),
    ],
)
async def test_a_ranked_bar_revise_keeps_its_window_only_when_restated(
    sent: dict[str, Any] | None, patched: dict[str, Any]
) -> None:
    """A ranked bar the caller drew over 2018-2020 is retitled, its recipe restated. The
    revise works out its window again, the bar's own latest period, unless the call
    sends the window again."""
    stored = {**_RANKED_BAR, "select": {"financingProvider": _MEMBERS[:4]}, "window": _YEARS}
    executor = _Answers(
        describe_component=[_described("cmp_1", stored)],
        describe_frame=[_view(_MEMBERS[:4], coverage=["2015", "2022"])],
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


async def test_a_title_revise_keeps_a_headlines_value_and_reads_no_frame() -> None:
    """A revise works out again only what depends on what it changes: a new title
    keeps the stored select and window, so a headline on Kenya stays on Kenya, with no
    `describe_frame` or `rank` that could refuse."""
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
        {"component_id": "cmp_1", "write_token": "cmw_1", "title": "Kenya's ODA"}, executor
    )

    assert result.ok, result.refusal
    assert executor.tools() == ["describe_component", "write_component"]
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"] == {"title": "Kenya's ODA"}


async def test_a_window_revise_sends_the_whole_new_window() -> None:
    """A window {2015, 2020} revised with {end: 2022} draws from the frame's first
    period, as a create with that window would: the patch carries the new window whole,
    which the platform puts in place of the stored one."""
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
            "window": {"end": "2022"},
            "show": _MEMBERS[:5],
        },
        executor,
    )

    assert result.ok, result.refusal
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"] == {"window": {"end": "2022"}}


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
        describe_frame=[ToolResult(content=[TextContent(type="text", text=json.dumps(view))])],
        write_component=[_written("cmp_1", "cmw_1")],
    )

    result = await run_chart(
        {"component_id": "cmp_1", "write_token": "cmw_1", "compare": "recipient"}, executor
    )

    assert result.ok, result.refusal
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"]["select"] == {"recipient": ["country/KEN", "country/UGA"]}


@pytest.mark.parametrize(
    ("period", "latest"),
    [
        ({"anchor": "latest"}, True),
        ({"anchor": "latest", "offset": 0}, True),
        ({"anchor": "latest", "offset": -1}, False),
        ("2022", False),
    ],
)
def test_a_latest_anchor_with_no_offset_is_the_latest_period(period: Any, latest: bool) -> None:
    assert _is_latest(period) is latest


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


async def test_a_headline_revise_of_show_alone_keeps_its_compare() -> None:
    """A headline selects one value of its compare, so the stored compare is read from
    that value, and a revise naming only show patches the value."""
    stored = {
        "type": "stat_card",
        "frame_ref": DEU,
        "select": {"financingProvider": _MEMBERS[0]},
        "change": {
            "basis": [{"anchor": "latest", "offset": -1}, LATEST],
            "derivation": "percent_change",
        },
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
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"] == {"select": {"financingProvider": _MEMBERS[1]}}


@pytest.mark.parametrize("offset", ["x", None, 1.5, True])
async def test_a_window_offset_that_is_no_whole_number_is_refused(offset: Any) -> None:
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
    assert (result.refusal or {})["fix"]["argument"] == "window"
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
        handlers={"chart": chart_handler(facts_of=_no_facts)},
        executor=_Replay(full_writes=True),
    )

    assert result.is_error is False
    assert (result.meta or {})[STEPS_META_KEY] == [
        {"id": "c", "op": "chart", "state": "ok", "code": None, "expansion": []}
    ]
    assert "write_token=cmw_Su0XPAJuAnbLHSi2OA4haA" in result.content[0].text


async def test_a_chart_step_the_plan_does_not_return_names_its_cards_caveats(
    catalogue: Catalogue,
) -> None:
    """presentation-mcp lists a card's caveats in its projection's footer, which a step
    the plan does not return leaves out, so the step's line names each caveat the
    card's resolved revision states, its kind and its sentence."""
    replay = _Replay(full_writes=True)
    key = _key("write_component", {"intent": DEU_TREND})
    recorded = replay.replies[key]
    envelope = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "presentation-mcp/tests/fixtures/resolved_revision/line_chart_description.json"
        ).read_text()
    )
    replay.replies[key] = ToolResult(
        content=recorded.content,
        structured_content=recorded.structured_content,
        meta={RESOLVED_PAYLOAD_META_KEY: envelope},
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
        handlers={"chart": chart_handler(facts_of=_no_facts), "filter": kept},
        executor=replay,
    )

    [line] = [ln for ln in result.content[0].text.splitlines() if ln.startswith("- c chart ok")]
    assert "warnings: provisional" in line
    assert (
        "caveats: provisional: Values of infectious disease control in 2024 are provisional."
        in line
    )


async def test_a_failed_plan_hands_back_a_finished_charts_component_in_completed(
    catalogue: Catalogue,
) -> None:
    """A host's model may read `structuredContent` alone, so a failed plan's `completed`
    maps a finished chart to its `component_id` and `write_token`, read from the fields
    presentation-mcp's reply carries them in, whatever a series label in its text says,
    and the chart's digest stays in the content."""
    replay = _Replay(full_writes=True)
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
        handlers={"chart": chart_handler(facts_of=_no_facts), "filter": refused},
        executor=replay,
    )

    text = result.content[0].text
    assert result.is_error is True
    envelope = result.structured_content or {}
    assert envelope["completed"] == {"c": {"component_id": component, "write_token": token}}
    # The one resent step's own mode is the top level's.
    assert (envelope["retry_mode"], envelope["fix"]) == ("retry_after_delay", {"resend": ["g"]})
    assert "[c] chart:\n" in text


async def test_a_chart_step_refused_beside_an_ok_step_makes_the_plan_an_error(
    catalogue: Catalogue,
) -> None:
    """A chart step whose write is refused for a spent allowance makes the plan an
    error with the allowance's retry guidance, and names the step that finished, whose
    digest stays in the content, so a retry resends the chart alone."""
    replay = _Replay(full_writes=True)
    replay.replies[_key("write_component", {"intent": DEU_TREND})] = refusal_result(
        code="allowance_exhausted",
        retry_mode=RetryMode.RETRY_AFTER_DELAY,
        message="Spent.",
        fix={},
        retry_after_s=3600.0,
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
        handlers={"chart": chart_handler(facts_of=_no_facts), "filter": kept},
        executor=replay,
    )

    envelope = result.structured_content or {}
    assert result.is_error is True
    assert envelope["code"] == "allowance_exhausted"
    # A finished step makes resending the call whole wrong, so the top level names the
    # step to resend, with its own retry mode and delay.
    assert envelope["retry_mode"] == RetryMode.RETRY_AFTER_DELAY
    assert envelope["retry_after_s"] == 3600.0
    assert envelope["fix"] == {"resend": ["c"]}
    assert envelope["completed"] == {"f": None}
    assert "[f] filter:\nfilter: kept." in result.content[0].text


async def _no_facts(frame: Mapping[str, str]) -> MoveFacts | None:
    return None


def _source(catalogue: Catalogue) -> Callable[[], Awaitable[Catalogue]]:
    async def source() -> Catalogue:
        return catalogue

    return source


async def test_a_chart_step_reads_the_facts_an_earlier_step_stated(catalogue: Catalogue) -> None:
    """`chart` reads move facts through `stated_facts`, as the macros do, so an
    over-cap rank on an earlier step's frame states the sum that step's facts state,
    with no call to dfo-apis."""
    facts = _facts(_stated_rank(aggregation="sum"))
    kept = ToolResult(
        content=[TextContent(type="text", text="filter: kept every row.")],
        structured_content=KEN_ALL,
        meta={
            MOVES_META_KEY: {
                "frame_ref": KEN_ALL,
                "moves": [],
                "facts": facts.model_dump(mode="json"),
            }
        },
    )
    replay = _Replay(
        {_key("filter", {"frame_ref": KEN_ALL, "predicates": []}): kept}, full_writes=True
    )
    stated = {"frame_ref": KEN_ALL, **_stated_rank(aggregation="sum")["arguments"], "limit": 8}
    replay.alias("rank", stated, as_={**stated, **_AT_LATEST, "aggregation": "sum"})
    plan = {
        "steps": [
            {"id": "f", "op": "filter", "args": {"frame_ref": KEN_ALL, "predicates": []}},
            {"id": "c", "op": "chart", "args": {"frame_ref": "f", "compare": "donor"}},
        ]
    }

    result = await run_steps(
        plan,
        catalogue=catalogue,
        handlers={"filter": verb_handler("filter"), CHART: chart_handler(facts_of=stated_facts)},
        executor=replay,
    )

    assert [s["state"] for s in (result.meta or {})[STEPS_META_KEY]] == ["ok", "ok"]
    assert replay.sent("rank") == [stated]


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
    public parent passes both, since `chart` declares write_component's view."""
    replay = _Replay()
    key = _key("write_component", {"intent": DEU_TREND})
    recorded = replay.replies[key]
    view_state = {**_RESOLVED, "view": {"revision": 1}}
    replay.replies[key] = ToolResult(
        content=recorded.content, structured_content=recorded.structured_content, meta=view_state
    )
    tool = ChartTool.build(executor=replay, facts_of=_no_facts, catalogue=_source(catalogue))

    answered = shape_result(
        await tool.run({"frame_ref": DEU, "recipe": "trend", "title": "Germany's ODA to Kenya"}),
        tool=tool,
    )

    assert answered.is_error is False
    assert answered.structured_content == recorded.structured_content
    assert answered.meta == view_state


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
                {
                    "component_id": "cmp_01M8EA9K7RHSEMB9KP4AMG1RE1",
                    "include_projection": "full",
                    "revision": 1,
                },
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
        ChartTool.build(executor=_Recorder(), facts_of=_no_facts, catalogue=_source(catalogue))
        if tool == "chart"
        else DescribeTool.build(catalogue=_source(catalogue), executor=_Recorder())
    )

    result = await built.run(arguments)

    envelope = json.loads(result.content[-1].text.splitlines()[-1])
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
    assert listed("chart").meta["ui"] == APP_META["ui"]
    assert APP_META["ui"]["resourceUri"].startswith("ui://")
    assert listed("describe").input_schema == DESCRIBE_SCHEMA
    assert described.is_error is False
    assert described.content[0].text.startswith("top_n(")
    assert charted.is_error is True
    assert json.loads(charted.content[0].text.splitlines()[-1])["code"] == "request_invalid"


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
                lost = {
                    "code": "frame_unavailable",
                    "retry_mode": "do_not_retry",
                    "message": "lost",
                }
                text = TextContent(type="text", text=json.dumps(lost))
                return op_result(
                    tool, ToolResult(content=[text], structured_content=lost, is_error=True)
                )
        view = {
            "dimensions": [
                {"name": "stat_var", "values": [STAT_VAR], "total_count": 1},
                {"name": "reporter", "values": list(REPORTERS), "total_count": 3},
            ],
            "coverage": ["2019", "2022"],
            "series_count": 3,
        }
        return op_result(
            tool, ToolResult(content=[TextContent(type="text", text=json.dumps(view))])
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
        read_window=platform.window,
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
    as Studio reads it from the retrieval's manifest. That lets the closed-window rule fire
    on `/mcp`. A definition that states none draws; an unreachable store refuses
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
        with caplog.at_level(logging.WARNING, logger=chart.logger.name), lookups_for_call():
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
        assert result.refusal["retry_after_s"] == chart._WINDOW_RETRY_S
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
    """Every `HarnessCode` `harness.rolling_cards` names: each refusal it builds."""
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
    assert _codes_admit_can_raise() == set(chart._WITHHELD_RETRY)
    for code, retry in chart._WITHHELD_RETRY.items():
        refusal = rolling_cards.CardWithheld(
            harness_refusal(code=code, message="in Studio's words")
        )

        answer = public_refusal(chart._withheld(refusal), name=CHART)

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
    return ToolResult(content=reply.content, meta={RESOLVED_PAYLOAD_META_KEY: resolved})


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
    """The basis `{latest, -1}` resolves as the card is stored, so its title is judged
    against the periods the platform drew, as Studio's is after the same write."""
    _patch_mint(monkeypatch, _open_mint_record)
    executor = _Rolling(written=_stored_write(title, basis=["2021", "2022"]))

    result = await run_chart(
        {
            "frame_ref": DEU,
            "recipe": "headline",
            "compare": "reporter",
            "show": [FRANCE],
            "title": title,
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
    monkeypatch.setattr(chart, "_WRITE_RESERVE_S", 0.0)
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
    monkeypatch.setattr(chart, "_WRITE_RESERVE_S", 0.0)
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
    """Studio reads the window only where `_refuse_closed_window` runs, and so does `/mcp`:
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
    """A window read past `_WINDOW_READ_S`, here the definition store's, refuses `service_unavailable` with
    `retry_after_delay` and writes nothing. The read is shielded and its answer kept
    (`RollingCards.kept_window`), so the retry draws the card with no second read."""
    monkeypatch.setattr(chart, "_WINDOW_READ_S", 0.02)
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
    `_WINDOW_READ_S` gives the starting call and a call that joined it a clean
    `service_unavailable`, and a retry once the read has finished is answered from it, the
    record read once."""
    monkeypatch.setattr(chart, "_WINDOW_READ_S", 0.1)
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
                return "window", await chart._window_read(cards, DEU)
            except chart._ChildRefusedError as refused:
                assert refused.result.child is not None
                return "refused", refused.result.child.code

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

    with pytest.raises(chart._RecordRefusedError) as refused:
        await chart._window_read(RollingCards(replay=None), DEU)

    assert refused.value.result.refusal is not None
    assert refused.value.result.refusal["code"] == code
    assert refused.value.result.refusal["fix"]["next_step"] == "get_data"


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
        with caplog.at_level(logging.WARNING, logger=chart.logger.name):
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
    real = chart._window_of

    async def counted(rolling: RollingCards, frame: Any) -> Any:
        asked.append(frame)
        return await real(rolling, frame)

    monkeypatch.setattr(chart, "_window_of", counted)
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
    """Studio reads the window of the one retrieval such a frame rests on from its
    lineage; `/mcp` reads it from the root's mint record and the definition it names."""
    ref, recipe = await rolling_scene.fixed()
    (root,) = recipe["roots"]
    set_definition_store(_Definitions({"requested_window": _CLOSED}))
    assert read_mint_record(root).scope.get("window") is None
    executor = _Rolling()

    try:
        result = await run_chart(
            {**_FRANCE_ONLY, "frame_ref": ref.model_dump(), "window": _RELATIVE},
            executor,
            rolling=RollingCards(replay=None, keep_recipes=True),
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
    return ToolResult(content=reply.content, meta={RESOLVED_PAYLOAD_META_KEY: resolved})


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
    reply = ToolResult(content=bar.content[:2], meta=bar.meta)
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
    monkeypatch.setattr(chart, "_WRITE_RESERVE_S", 0.4)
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
    cards = RollingCards(replay=None, keep_recipes=True)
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
    monkeypatch.setattr(chart, "_WRITE_RESERVE_S", 0.0)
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

    build_combined_mcp(settings=Settings(mcp_api_token=TOKEN), call_limit_s=20.0)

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
    middleware = _ExternalCallBudget(deadline_s=external_deadline_s(limit_s))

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
            rolling=RollingCards(replay=None, keep_recipes=True),
        )

    assert result.refusal is not None
    assert result.refusal["code"] == code
    assert result.refusal["retry_mode"] == retry
    assert (code == "internal_error") is any(
        r.levelno == logging.ERROR and unread in r.getMessage() for r in caplog.records
    )


@pytest.mark.parametrize("coverage", [["2022", "2022"], ["2022-Q4", "2022-Q4"]])
async def test_a_compare_over_the_cap_on_a_frame_of_one_period_is_ranked_at_that_period(
    coverage: list[str],
) -> None:
    """With one period there is nothing to pin among, so the rank is at that period and
    never at the latest, which names a period the frame may gain."""
    ranked = ToolResult(content=[TextContent(type="text", text="rank")], structured_content=_RANKED)
    executor = _Answers(
        describe_frame=[
            _view(_MEMBERS, coverage=coverage),
            _view(_MEMBERS[:5], coverage=coverage),
        ],
        rank=[ranked],
        write_component=[_WROTE],
    )

    async def no_facts(frame: Mapping[str, str]) -> MoveFacts | None:
        return None

    result = await run_chart({"frame_ref": DEU, "recipe": "trend"}, executor, facts_of=no_facts)

    assert result.ok, result.text
    [(_, rank)] = [call for call in executor.calls if call[0] == "rank"]
    assert (rank["window_start"], rank["window_end"]) == (coverage[0], coverage[0])
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert "window" not in write["intent"]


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
    cards = RollingCards(replay=None, keep_recipes=True)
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
        with caplog.at_level(logging.ERROR, logger=chart.logger.name):
            result = await run_chart(
                {"frame_ref": DEU, **_RELATIVE_TREND}, executor, rolling=RollingCards(replay=None)
            )
    finally:
        set_definition_store(None)

    assert [r.levelno for r in caplog.records if r.name == chart.logger.name] == [logging.ERROR]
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


async def test_a_chart_over_the_cap_on_a_rolling_frame_is_refused_and_no_rank_cuts_it(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Studio cuts no select over the cap on a rolling frame, since a list of the largest
    values picked today would not follow a period that moves. `/mcp` refuses it
    `show_over_cap` with no rank and no write, and draws it once `show` names the values."""
    monkeypatch.setitem(chart.CAPS, "trend", 2)
    ref, _ = await rolling_scene.rolling()
    cards = RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE)
    arguments = {"frame_ref": ref.model_dump(), "recipe": "trend", "compare": "reporter"}
    executor = _Rolling()

    refused = await run_chart(arguments, executor, rolling=cards)

    assert refused.refusal is not None
    assert refused.refusal["code"] == "show_over_cap"
    assert refused.refusal["fix"]["argument"] == "show"
    assert [tool for tool, _ in executor.calls if tool in {"rank", "write_component"}] == []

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
            rolling=RollingCards(replay=None, keep_recipes=True),
        )
    finally:
        set_definition_store(None)

    assert result.ok, result.refusal
    assert len(executor.sent("write_component")) == 1


async def test_a_frame_whose_view_rolls_is_not_cut_though_its_recipe_cannot_be_read() -> None:
    """Studio reads whether a frame rolls from its `describe_frame` view. An `ops_` frame
    whose view rolls and whose recipe dfo-apis does not hold (`DerivedUnread` that is not
    retryable) is refused over the cap, as Studio refuses it, though `RollingCards.frame`
    finds it fixed."""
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
        describe_frame=[ToolResult(content=[TextContent(type="text", text=json.dumps(view))])]
    )

    async def unheld(ref: FrameRef) -> None:
        raise DerivedUnread(code="recipe_not_found", retryable=False, detail=ref.spec_id)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rolling_cards, "derived_recipe", unheld)
        result = await run_chart(
            {"frame_ref": frame, "recipe": "trend"},
            executor,
            rolling=RollingCards(replay=None, keep_recipes=True),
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
    ],
)
@pytest.mark.parametrize("period", list(_PARITY_WINDOWS))
@pytest.mark.parametrize("definition", list(_PARITY_DEFINITIONS))
async def test_studio_and_mcp_admit_a_card_the_same_way(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch, shape: str, period: str, definition: str
) -> None:
    """The same frame, intent and window go through Studio's `McpExecutor` and the public
    chart's `_Run.write` with recording fakes for the platform. Both send the same
    arguments or refuse with the same code, the window each reads being the one the case
    states: Studio's lineage always holds it, and `/mcp` reads it from the mint record and
    the definition store, which a shape leaves whole or with a fault (`persist_failed`: the
    definition was never stored, so only the record's `scope.window` states it). Deadlines
    and holds are `/mcp`'s own contract and are not compared.

    `/mcp` differs from Studio in the shapes below, each asserted: where no stored object
    states the window of a card with a relative period, it refuses (`unheld`, a derived
    frame dfo-apis holds no recipe of, `recipe_not_found`, and `both_missing`, no record in
    the store or at dfo-apis and no definition, `frame_unavailable`; a record only dfo-apis
    names (`record_named`) is read as the store's would be, so it matches Studio unless it
    and the definition state no window, when it refuses `frame_unavailable` too; `integrity`, a record that failed its check and no
    definition, `frame_integrity_failed`; `persist_failed` with no window stated, a valid
    record whose scope has none and a definition that was never stored,
    `frame_unavailable`), while Studio judges from its lineage."""
    window_asked = _PARITY_DEFINITIONS[definition]
    stated = window_asked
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

    # Studio.
    studio_sent: list[dict[str, Any]] = []
    studio = McpExecutor(settings=Settings(), card_replay=Replays(rolling_scene))

    async def frame_view(_: Any) -> Any:
        return view_body

    async def stored(_: Any) -> None:
        return None

    async def requested_window(_: Any) -> Any:
        return stated

    async def retried(tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        studio_sent.append(args)
        return {"outcome": "sent"}

    monkeypatch.setattr(studio, "_frame_view", frame_view)
    monkeypatch.setattr(studio, "_stored_component", stored)
    monkeypatch.setattr(studio, "_requested_window", requested_window)
    monkeypatch.setattr(studio, "_retried", retried)
    studio_answer = await studio(tool="write_component", args={"intent": intent})

    # `/mcp`.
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
    held = (
        None
        if shape in {"both_missing", "integrity", "persist_failed", "record_named"}
        else ({"requested_window": stated} if stated else {})
    )
    set_definition_store(_Definitions(held))
    mcp_executor = _Rolling()
    cards = RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE, keep_recipes=True)
    run = chart._Run(executor=chart._ReadOnce(mcp_executor), facts_of=None, rolling=cards)
    try:
        await run.write({"intent": intent})
        mcp_answer: tuple[str, Any] = ("sent", mcp_executor.sent("write_component"))
    except chart._ChildRefusedError as refused:
        assert refused.result.child is not None
        mcp_answer = ("refused", refused.result.child.code)
    finally:
        set_definition_store(None)

    if studio_answer.get("outcome") == "refusal":
        studio_result: tuple[str, Any] = ("refused", studio_answer["refusal"]["code"])
    else:
        studio_result = ("sent", list(studio_sent))
    refuses = {
        "unheld": "recipe_not_found",
        "unread": "artifact_expired",
        "both_missing": "frame_unavailable",
        "integrity": "frame_integrity_failed",
    }
    if shape in {"persist_failed", "record_named"} and window_asked is None:
        # A record whose scope states no window and no definition: the one dfo-apis names,
        # or the one the store holds for a frame whose definition was never stored.
        refuses = {shape: "frame_unavailable"}
    if period == "relative" and shape in refuses:
        # Studio judges from its lineage; `/mcp` has no stored object that states the window.
        if stated == _CLOSED:
            assert studio_result == ("refused", HarnessCode.RELATIVE_PERIOD_ON_CLOSED_WINDOW)
        else:
            assert studio_result[0] == "sent"
        assert mcp_answer == ("refused", refuses[shape])
    else:
        assert mcp_answer == studio_result


class _Ranking(_Rolling):
    """`_Rolling` that answers a `rank` with a refusal, so a chart that ranks to cut an
    over-cap compare is seen to have tried."""

    async def call(self, tool: str, arguments: Mapping[str, Any]) -> OpResult:
        if tool == "rank":
            self.calls.append((tool, dict(arguments)))
            return refused_op(
                "rank",
                code="internal_error",
                retry_mode=RetryMode.DO_NOT_RETRY,
                message="no rank in this test",
                fix={},
            )
        return await super().call(tool, arguments)


def _studio_cuts(total: int) -> bool:
    """Whether Studio's `cut_dimension` cuts a compare of `total` values over a frame that
    does not roll, with no periods counted from the latest data."""
    view = {
        "rolling": False,
        "dimensions": [
            {"name": "financingProvider", "values": [], "plural": True, "total_count": total}
        ],
    }
    request = ChartRequest(type="line_chart", select={})
    return cut_dimension(request, {}, view, rolls=False) is not None


@pytest.mark.parametrize(
    ("recipe", "window"),
    [("ranked_bar", {"start": "2023", "end": "2023"}), ("trend", None)],
)
async def test_studio_and_mcp_cut_a_default_placed_compare_at_a_pinned_period(
    recipe: str, window: dict[str, Any] | None
) -> None:
    """A compare over the cap with no window is ranked at the latest period by default.
    Studio cuts it and pins its card at the cut's period (`harness.chart_intent.decide`); `/mcp` ranks at a
    concrete period too, the frame's coverage end, 2023, for every recipe, and draws a
    ranked bar there, so no rank is taken at a latest period that would move."""
    count = CAPS[recipe] + 1
    executor = _Leaders(count)

    async def no_facts(frame: Mapping[str, str]) -> MoveFacts | None:
        return None

    result = await run_chart({"frame_ref": DEU, "recipe": recipe}, executor, facts_of=no_facts)

    assert _studio_cuts(count)
    assert result.ok, result.text
    [rank] = executor.sent("rank")
    assert (rank["window_start"], rank["window_end"]) == ("2023", "2023")
    [write] = executor.sent("write_component")
    assert write["intent"].get("window") == window
    assert [call for call in executor.calls if call[0] == "write_component"] == [
        ("write_component", {"intent": write["intent"]})
    ]


async def test_a_default_placed_compare_is_pinned_at_the_coverage_end_where_studio_pins_the_shared_period() -> (
    None
):
    """The fifth divergence from Studio. Of 8 donors, 3 report 2023. Studio places the card
    at the latest period every selected series holds (`frame_latest_shared_period`), 2022,
    which needs the rows. `/mcp` reads no rows and pins the frame's coverage end, 2023."""
    donors = [f"country/D{i:02d}" for i in range(8)]
    rows = [
        {**drawn_cards.coordinates(donor), "time_period": period, "value": 1.0}
        for i, donor in enumerate(donors)
        for period in ("2021", "2022") + (("2023",) if i < 3 else ())
    ]
    frame = FrameColumns(Frame.build(role_keys=["observationAbout"], rows=rows))
    columns = ["observationAbout"]
    assert frame_latest_shared_period(frame, select={}, columns=columns) == "2022"

    executor = _Leaders(CAPS["ranked_bar"] + 1)

    async def no_facts(frame: Mapping[str, str]) -> MoveFacts | None:
        return None

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "ranked_bar"}, executor, facts_of=no_facts
    )

    assert result.ok, result.text
    [rank] = executor.sent("rank")
    assert (rank["window_start"], rank["window_end"]) == ("2023", "2023")


async def test_studio_and_mcp_cut_a_quarterly_headline_at_the_period_and_the_one_before() -> None:
    """A headline over the cap with no window on a quarterly frame is cut at the period the
    facts say is complete through, 2022-Q4, and drawn against the quarter before it, as
    Studio compares a stat card's period; a quarter does not fall back to a year."""
    coverage = ["2015-Q1", "2023-Q2"]
    facts = MoveFacts.model_validate(
        {"version": 2, "calls": [], "periods": {"complete_through": "2022-Q4"}}
    )
    ranked = ToolResult(content=[TextContent(type="text", text="rank")], structured_content=_RANKED)
    executor = _Answers(
        describe_frame=[
            _view(_MEMBERS[:30], coverage=coverage),
            _view(_MEMBERS[20:21], coverage=coverage),
        ],
        rank=[ranked],
        write_component=[_WROTE],
    )

    async def facts_of(frame: Mapping[str, str]) -> MoveFacts | None:
        return facts

    result = await run_chart(
        {"frame_ref": DEU, "recipe": "headline", "compare": "financingProvider"},
        executor,
        facts_of=facts_of,
    )

    assert _studio_cuts(30)
    assert result.ok, result.text
    [(_, rank)] = [call for call in executor.calls if call[0] == "rank"]
    assert (rank["window_start"], rank["window_end"]) == ("2022-Q4", "2022-Q4")
    [(_, write)] = [call for call in executor.calls if call[0] == "write_component"]
    assert write["intent"]["window"] == {"start": "2022-Q3", "end": "2022-Q4"}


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
    """A headline's pinned window is the period and the one before it, in the period's own
    grain, for a year, a quarter or a month; a span has none."""
    assert chart._previous_period(period) == before


@pytest.mark.parametrize("latest", [False, True], ids=["fixed-periods", "latest-periods"])
@pytest.mark.parametrize("rolling", [True, False], ids=["rolling-frame", "fixed-frame"])
async def test_studio_and_mcp_cut_an_over_cap_compare_on_the_same_frames(
    rolling_scene: Scene, monkeypatch: pytest.MonkeyPatch, rolling: bool, latest: bool
) -> None:
    """A compare past the cap is cut to its largest members on a frame whose period does
    not move, by Studio (`cut_dimension`) and by `/mcp` (a rank). Neither cuts a rolling
    frame, nor a chart counting its periods from the latest data (Studio's `latest_periods`,
    `/mcp`'s relative window): `/mcp` refuses `show_over_cap` where Studio draws no cut."""
    monkeypatch.setitem(chart.CAPS, "trend", 2)
    ref, _ = await rolling_scene.rolling() if rolling else await rolling_scene.fixed()
    frame = ref.model_dump()
    view = {
        "rolling": rolling,
        "dimensions": [{"name": "reporter", "values": [], "plural": True, "total_count": 30}],
    }
    request = ChartRequest(type="line_chart", select={}, latest_periods=3 if latest else None)
    studio_cuts = cut_dimension(request, {}, view, rolls=rolling) is not None
    executor = _Ranking()
    arguments: dict[str, Any] = {"frame_ref": frame, "recipe": "trend", "compare": "reporter"}
    if latest:
        arguments["window"] = _RELATIVE

    result = await run_chart(
        arguments,
        executor,
        rolling=RollingCards(replay=Replays(rolling_scene), surface=MCP_SURFACE),
    )

    ranked = any(tool == "rank" for tool, _ in executor.calls)
    refused_over_cap = result.refusal is not None and result.refusal["code"] == "show_over_cap"
    assert studio_cuts == ranked
    assert studio_cuts != refused_over_cap
