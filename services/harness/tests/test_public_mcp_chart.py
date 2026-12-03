"""`chart` and `describe` on `/mcp` (`harness.public_mcp.chart`, `harness.public_mcp.describe`).

The chart cases replay recorded dfo replies: `fixtures/public_mcp_chart_replies.json` holds
the `describe_frame`, `rank` and `write_component` replies deployed dev's analysis and
presentation tools gave
to charts of Ethiopia's and Kenya's ODA, keyed by tool and arguments. A call with no recording
fails the test, so a changed expansion shows as the call it now sends.
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import pytest
from common.echoed_text import MAX_LABEL_CHARS
from common.materialisation import (
    DEFAULT_MINT_OPTIONS,
    FrameRef,
    InMemoryMaterialisationStore,
    MintRecord,
    set_store,
)
from common.move_facts import MoveFacts
from common.next_moves import MOVES_META_KEY
from common.refusal import RetryMode
from common.refusal_result import refusal_result
from data_mcp import client_holder
from fastmcp import Client
from fastmcp.tools.base import ToolResult
from harness.chart_binding import chart_draws
from harness.combined_mcp import CHILDREN, HANDLERS, build_combined_mcp
from harness.public_mcp import chart as chart_module
from harness.public_mcp.catalogue import CHART, DESCRIBE_SCHEMA, Catalogue, read_catalogue
from harness.public_mcp.chart import CAPS, ChartTool, _is_latest, chart_handler, run_chart
from harness.public_mcp.describe import DescribeTool, describe_ref
from harness.public_mcp.macros import stated_facts
from harness.public_mcp.ops import (
    OpResult,
    op_result,
    refused_op,
    verb_handler,
)
from harness.public_mcp.steps import STEPS_META_KEY, run_steps
from harness.public_parent import public_tool, shape_result
from harness.settings import Settings
from mcp.types import TextContent
from presentation_mcp.platform_contract import RESOLVED_PAYLOAD_META_KEY
from presentation_mcp.server import APP_META, _write_result

from .test_chart_binding import COVERAGES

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


def _written(component_id: str, token: str) -> ToolResult:
    """A create's reply in `write_component`'s shape: projection, payload, token."""
    return ToolResult(
        content=[
            TextContent(type="text", text=f"Bar chart (`{component_id}`, revision 1)."),
            TextContent(type="text", text=json.dumps({"component_id": component_id})),
            TextContent(type="text", text=f"write_token: {token}"),
        ]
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
_AT_LATEST = {"rank_by": _DONORS, "window_start": LATEST, "window_end": LATEST}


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
        pytest.param(None, None, _AT_LATEST, id="no-facts"),
        pytest.param(
            _facts(_stated_rank(aggregation=None)),
            None,
            _stated_rank(aggregation=None)["arguments"],
            id="stated-rank-no-sum",
        ),
        pytest.param(
            _facts(_stated_rank(aggregation="sum", code="rank_ties")),
            None,
            _AT_LATEST,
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
    """Kenya's 117 donors over 2015-2022 draw as the 8 largest at the window's end. A
    stated rank over donors places the latest period at its own end, the last complete
    year, and the rank states `aggregation` only when that stated rank runs with one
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
        return OpResult(op=tool, content=[TextContent(type="text", text="written")])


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
        return OpResult(op=tool, content=[TextContent(type="text", text="written")])

    def sent(self, tool: str) -> list[dict[str, Any]]:
        return [arguments for name, arguments in self.calls if name == tool]


@pytest.mark.parametrize(
    ("window", "at", "leaders"),
    [
        pytest.param(None, "2022", "2022", id="default-last-complete-year"),
        pytest.param({"end": LATEST}, LATEST, "latest", id="explicit-latest"),
    ],
)
async def test_a_ranked_bar_draws_the_period_its_members_were_ranked_at(
    window: dict[str, Any] | None, at: Any, leaders: str
) -> None:
    """With more donors than a ranked bar draws, the rank that picks them and the bars
    drawn name one period: by default the last complete year the facts' rank states,
    2022, though 2023's leaders differ, and the latest period when the caller asks."""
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
        pytest.param(None, LATEST, "the latest period", id="no-complete-period"),
    ],
)
async def test_a_stated_rank_with_no_window_is_placed_at_one_period(
    complete_through: str | None, at: Any, named: str
) -> None:
    """A stated rank over donors with no window, over a frame of 2015-2023, ranks, draws
    and names one period: the last the facts say is complete, else the latest."""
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


_WROTE = ToolResult(content=[TextContent(type="text", text="Table (`cmp_1`, revision 1).")])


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

    monkeypatch.setattr(chart_module, "frame_verdict", frame_verdict)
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
                meta=view_state,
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
    assert (result.structured_content, result.meta) == (shell, view_state)
    assert table.text in result.text
    payloads = [json.loads(b.text) for b in result.content[1:] if b.text.startswith("{")]
    assert [(p["component_id"], p["revision"]) for p in payloads] == [(component, 1)]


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
_AT_LATEST_WINDOW = {"start": LATEST, "end": LATEST}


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
            _AT_LATEST_WINDOW,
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
        pytest.param(None, {"window": _AT_LATEST_WINDOW}, id="derived-again"),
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
        handlers={"filter": verb_handler("filter"), CHART: HANDLERS[CHART]},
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
    view_state = {"view": {"revision": 1}}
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
