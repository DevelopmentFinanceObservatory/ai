"""The public parent at `/mcp/`: the tools it lists, its token bound, and the
admission costs its tools declare.

Every test runs presentation-mcp against the recorded release, in place of apis, so
the children's tools mount at their deployed size.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import Any, override

import httpx2
import pytest
import tiktoken
from analysis_mcp.server import mcp as analysis_mcp
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.stores.holder import get_store as get_frame_store
from common.mcp.component_pin import component_pin
from common.mcp.meta_keys import MOVES_META_KEY
from common.moves.rules import FrameMoves, Move
from common.service import auth as mcp_auth
from common.service.call_limit import EXTERNAL_CALL_LIMIT_S
from data_mcp.definitions.holder import set_store
from data_mcp.definitions.identity import canonicalize
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.frames.parse import frame_from_parquet_bytes
from data_mcp.frames.register import MaterialisationOutcome, _read_outcome
from data_mcp.get_data import mint
from data_mcp.server import PUBLIC_SHAPES as DATA_PUBLIC_SHAPES
from data_mcp.server import mcp as data_mcp
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream import holder as client_holder
from data_mcp.upstream.client import UpstreamClient
from fastmcp import Client, FastMCP
from fastmcp.client.transports import StreamableHttpTransport
from harness.public_mcp.catalogue import PASSTHROUGH_TOOLS, compact_json
from harness.public_mcp.combined import PUBLIC_TOOLS, build_combined_mcp
from harness.public_mcp.server.admission import (
    AdmissionCost,
    ExternalCallBudget,
    PublicLimits,
    ToolCost,
    external_deadline_s,
)
from harness.public_mcp.server.middleware import PUBLIC_SOURCES_POINTER, public_tool
from harness.public_mcp.server.next_line import NextLine
from harness.public_mcp.server.parent import build_public_parent, public_http_app
from harness.server import create_app
from harness.settings import Settings
from presentation_mcp import server
from presentation_mcp.assembler.contract import Caller, WriteReply
from presentation_mcp.server import mcp as presentation_mcp
from testkit.clock import until
from testkit.env import clean_env

from ...support.public_mcp.public_mcp_server import (  # noqa: F401  # the autouse fixture
    COMBINED,
    TOKEN,
    StubPlatform,
    envelope_of,
    minted_with_a_scalar_rank_by,
    serve_recorded_release,
)
from ...support.resolved_revision import resolved_revision

_clean_env = clean_env(("DATABASE_URL", "PORT"))


async def _surface(client: Client, *, mode: str) -> dict[str, Any]:
    """The instructions and `tools/list` `client` reads, as JSON."""
    listed = await client.list_tools_mcp()
    if mode == "legacy":
        instructions = client.instructions
    else:
        instructions = (await client.session.send_discover(mode))["instructions"]
    return {
        "instructions": instructions,
        "tools": listed.model_dump(mode="json", by_alias=True, exclude_none=True)["tools"],
    }


def _without_descriptions(node: Any) -> Any:
    """`node` with every description left out, an argument value's included."""
    if isinstance(node, list):
        return [_without_descriptions(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {
        key: _without_descriptions(value)
        for key, value in node.items()
        if not (key == "description" and isinstance(value, str))
    }


def _listed_field(schema: dict[str, Any], path: str) -> dict[str, Any]:
    """The property a `PublicShape.fields` path names in `schema`."""
    node = schema
    for name in path.split("."):
        node = node.get("items", node)["properties"][name]
    return node


def _descriptions(node: Any) -> list[str]:
    """Every description in `node`, a listed tool, its own included."""
    if isinstance(node, list):
        return [text for item in node for text in _descriptions(item)]
    if not isinstance(node, dict):
        return []
    return [
        text
        for key, value in node.items()
        for text in (
            [value] if key == "description" and isinstance(value, str) else _descriptions(value)
        )
    ]


async def _declared_by_children() -> dict[str, dict[str, Any]]:
    """Each child tool as `public_tool` declares it, as JSON, by name."""
    declared: dict[str, dict[str, Any]] = {}
    for child in (data_mcp, analysis_mcp, presentation_mcp):
        for tool in await child.list_tools(run_middleware=False):
            mcp_tool = public_tool(tool).to_mcp_tool()
            declared[tool.name] = mcp_tool.model_dump(mode="json", by_alias=True, exclude_none=True)
    return declared


@pytest.mark.parametrize(
    ("mode", "revision"),
    [("legacy", "2025-11-25"), ("2026-07-28", "2026-07-28")],
    ids=["2025-11-25", "2026-07-28"],
)
async def test_mcp_lists_its_seven_tools_and_serves_no_other(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client:
            assert client.protocol_version == revision
            surface = await _surface(client, mode=mode)
            hidden = await client.call_tool(
                "aggregate", {"frame_ref": {"spec_id": "spec_1"}}, raise_on_error=False
            )
        declared = await _declared_by_children()

    listed = [tool["name"] for tool in surface["tools"]]
    assert sorted(listed) == sorted(PUBLIC_TOOLS)
    # Each child tool is listed under its own name, title, annotations and arguments,
    # with shorter descriptions.
    passed = [tool for tool in surface["tools"] if tool["name"] in PASSTHROUGH_TOOLS]
    assert sorted(tool["name"] for tool in passed) == sorted(PASSTHROUGH_TOOLS)
    for tool in passed:
        child = declared[tool["name"]]
        for key in ("title", "annotations"):
            assert tool.get(key) == child.get(key), (tool["name"], key)
        assert _without_descriptions(tool["inputSchema"]) == _without_descriptions(
            child["inputSchema"]
        )
        assert len(tool["description"]) < len(child["description"]), tool["name"]
        assert len(json.dumps(tool["inputSchema"])) < len(json.dumps(child["inputSchema"]))
    # A field the child's public shape describes is listed with that text whole.
    for tool in passed:
        shape = DATA_PUBLIC_SHAPES.get(tool["name"])
        for path, text in (shape.fields if shape else {}).items():
            assert _listed_field(tool["inputSchema"], path)["description"] == text, path
    # No listed description is cut mid-clause.
    cut = [
        (tool["name"], text)
        for tool in surface["tools"]
        for text in _descriptions(tool)
        if text.endswith((" ...", ";"))
    ]
    assert cut == []
    assert set(re.findall(r"`(\w+)`", surface["instructions"])) == set(listed)
    assert envelope_of(hidden) == {
        "code": "tool_not_found",
        "retry_mode": "correct_and_retry",
        "fix": {"tools": sorted(PUBLIC_TOOLS)},
    }


# The `/mcp/` surface a client reads before its first call, in o200k tokens, as a
# 2025-11-25 client receives it: the compact JSON of the whole `tools/list`, titles and
# annotations included, and the server instructions, each with its own bound.
TOOLS_TOKEN_BOUND = 4_200
INSTRUCTIONS_TOKEN_BOUND = 250


async def test_the_served_surface_stays_within_its_token_bound(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    encoding = tiktoken.get_encoding("o200k_base")
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client,
    ):
        surface = await _surface(client, mode="legacy")

    counted = {tool["name"]: len(encoding.encode(compact_json(tool))) for tool in surface["tools"]}
    counted["instructions"] = len(encoding.encode(surface["instructions"]))
    tools = len(encoding.encode(compact_json(surface["tools"])))

    assert tools <= TOOLS_TOKEN_BOUND, (tools, counted)
    assert counted["instructions"] <= INSTRUCTIONS_TOKEN_BOUND, counted


# Search's answer to a part it could not match: one `no_data` part that offers nothing
# nearby, so nothing to register.
_NO_MATCH = {
    "schema_version": 1,
    "kind": "resolution",
    "query_echo": {"entry_path": "parsed", "extract_skipped": False},
    "diagnostics": {"engine_build": "test", "trace_id": "trace-1", "warnings": []},
    "parts": [
        {
            "variable_text": "number of lighthouses",
            "status": "no_data",
            "warnings": [],
            "no_data": {"category": "unresolved", "reason": "variable_not_resolved"},
        }
    ],
}


@dataclasses.dataclass
class _Minted:
    """A frame `get_data` mints through `/mcp`, and the dfo-apis paths the calls read."""

    spec_id: str
    snapshot: str
    requested: list[str]


@contextlib.asynccontextmanager
async def _minting_app(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    pg_database_url: str,
) -> AsyncIterator[tuple[Any, _Minted]]:
    """The harness app with dfo-apis answering search with `_NO_MATCH` and holding one
    minted frame, whose file's facts the snapshot states, under a running lifespan."""
    manifest, frame = minted_with_a_scalar_rank_by()
    identity = manifest["definition"]["identity"]
    spec_id = manifest["definition"]["spec_id"]
    ref = FrameRef.model_construct(spec_id=spec_id, content_version=manifest["content_version"])
    minted = _Minted(
        spec_id=spec_id,
        snapshot=f"/api/datasets/{spec_id}/{manifest['content_version']}",
        requested=[],
    )
    digest = "sha256:" + "d" * 64

    async def materialise(**_: Any) -> MaterialisationOutcome:
        outcome = _read_outcome(frame_from_parquet_bytes(frame), ref=ref, attempts=1)
        return dataclasses.replace(outcome, frame_ref=ref)

    def handler(request: httpx2.Request) -> httpx2.Response:
        minted.requested.append(request.url.path)
        if request.url.path == "/api/search/resolve":
            return httpx2.Response(200, json=_NO_MATCH)
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=manifest)
        if request.url.path == minted.snapshot:
            entry = {"artifact_digest": digest, "move_facts": manifest["move_facts"]}
            return httpx2.Response(200, json={"artifacts": [entry]})
        return httpx2.Response(404, json={})

    monkeypatch.setattr(mint, "materialise_and_register", materialise)
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        store = InMemoryDefinitionStore()
        await store.put_many(
            [
                StoredDefinition(
                    spec_id=spec_id, schema_version=1, canonical_bytes=canonicalize(identity)
                )
            ]
        )
        set_store(store)
        await get_frame_store().put_mint_record(
            MintRecord(frame=ref, dataset=ref, options={}, artifact_digest=digest)
        )
        client_holder.set_client(
            UpstreamClient(settings=DataMcpSettings(), transport=httpx2.MockTransport(handler))
        )
        try:
            yield app, minted
        finally:
            client_holder.set_client(None)


async def test_a_search_and_a_get_data_run_through_mcp(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """`search`'s answer to a part it could not match points at `describe`.
    `get_data`'s line offers `top_n` from the facts the frame's own file states in
    dfo-apis' snapshot, read through its mint record, the facts `top_n` itself reads."""
    async with (
        _minting_app(monkeypatch, running_lifespan, pg_database_url) as (app, minted),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client,
    ):
        searched = await client.call_tool(
            "search", {"parts": [{"variable": "number of lighthouses"}]}
        )
        fetched = await client.call_tool("get_data", {"spec_id": minted.spec_id})

    assert minted.requested[:2] == ["/api/search/resolve", "/api/datasets"]
    assert minted.snapshot in minted.requested
    assert searched.content[0].text.startswith("Search could not resolve this ask.")
    # `/mcp` lists no `sources` tool: its digest points at `describe`.
    assert searched.content[0].text.endswith(PUBLIC_SOURCES_POINTER)
    assert fetched.is_error is False
    assert minted.spec_id in fetched.content[0].text
    # Each answer is the digest, with no structured content.
    assert (searched.structured_content, fetched.structured_content) == (None, None)
    # The line offers the frame's moves as `run_steps` operations, and the moves are not
    # passed on.
    assert fetched.content[0].text.rpartition("\n\n")[2] == "Next: top_n, share_of, filter, chart"
    assert MOVES_META_KEY not in (fetched.meta or {})


_FRAME_IN_TEXT = re.compile(r"spec_id=(spec_[0-9a-f]{32}), content_version=(cv_[0-9a-f]{32})")
# The words naming a component in a reply, as `component_pin` writes them, with the id
# captured.
_COMPONENT_IN_TEXT = re.compile(
    re.escape(component_pin(component_id="CMP", revision=987))
    .replace("CMP", r"(cmp_[A-Za-z0-9_-]+)")
    .replace("987", r"\d+")
)


class _HoldingPlatform(StubPlatform):
    """`StubPlatform` that also describes any frame as one series over 2015-2022 and
    holds the chart it creates, so `describe` reads it back."""

    intent: dict[str, Any] | None = None

    @override
    async def create_component(
        self, *, intent: dict[str, Any], caller: Caller, rebuild_lost_frames: bool = False
    ) -> WriteReply:
        self.intent = intent
        return await super().create_component(intent=intent, caller=caller)

    async def get_frame_view(self, *, frame_ref: Mapping[str, Any], **_: Any) -> dict[str, Any]:
        return {
            **frame_ref,
            "dimensions": [{"name": "stat_var", "values": ["dcid:X"], "total_count": 1}],
            "coverage": ["2015", "2022"],
            "series_count": 1,
        }

    @override
    async def get_component(self, *, component_id: str, revision: int | None) -> Any:
        payload = resolved_revision("line_chart", component_id=component_id, revision=1)
        return {
            "component_id": component_id,
            "revision": 1,
            "stored_intent": self.intent or {},
            "fact_summary": {},
            "resolved_payload": payload,
        }


async def test_a_text_only_client_reads_a_charts_lead_summary_and_source_from_text_alone(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A 2025-11-25 client that reads no structured content searches, fetches and charts
    the frame, and the chart's text alone holds what it needs: a lead naming the
    component as `component_pin` writes it, a summary line per drawn series, and the
    source, with no `structuredContent`. `describe` on the pinned id names the same
    component and returns the same summary and source."""
    monkeypatch.setattr(server, "PlatformAssembler", _HoldingPlatform)
    async with (
        _minting_app(monkeypatch, running_lifespan, pg_database_url) as (app, minted),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode="legacy") as client,
    ):
        assert client.protocol_version == "2025-11-25"
        await client.call_tool("search", {"parts": [{"variable": "what data do you have"}]})
        fetched = await client.call_tool("get_data", {"spec_id": minted.spec_id})
        [frame] = _FRAME_IN_TEXT.findall(_texts(fetched))[-1:]
        charted = await client.call_tool(
            "chart",
            {"frame_ref": {"spec_id": frame[0], "content_version": frame[1]}},
            raise_on_error=False,
        )
        [component] = _COMPONENT_IN_TEXT.findall(_texts(charted))[:1]
        described = await client.call_tool("describe", {"ref": component})

    drawn, read = _texts(charted), _texts(described)
    assert charted.is_error is False, drawn
    assert charted.structured_content is None
    lead, *summary, source = drawn.splitlines()
    assert _COMPONENT_IN_TEXT.findall(lead) == [component]
    # One summary line per drawn series, each with its endpoints and extremes, then at
    # most one line naming the unit the figures leave out ("Values are in ...").
    series = [line for line in summary if not line.startswith("Values are in ")]
    assert series, drawn
    assert len(summary) - len(series) <= 1, summary
    assert all(
        all(word in line for word in ("first", "latest", "lowest", "highest")) for line in series
    ), summary
    assert source.startswith("Source: "), source
    assert described.is_error is False, read
    assert _COMPONENT_IN_TEXT.findall(read) == [component]
    # describe reads back what the chart drew, under its own lead.
    assert read.splitlines()[1:] == [*summary, source]


def _texts(result: Any) -> str:
    return "\n".join(block.text for block in result.content if hasattr(block, "text"))


async def _carried(carried: FrameMoves) -> Sequence[Move]:
    """The moves a result carries, offered as the child names them."""
    return carried.offered()


def _costed_parent(
    limits: PublicLimits, cost: AdmissionCost
) -> tuple[Any, list[str], dict[str, asyncio.Event]]:
    """A public parent over a probe whose `hold` waits for its key's event and whose
    `heavy` costs `cost`."""
    probe = FastMCP(name="probe")
    started: list[str] = []
    releases = {"unit": asyncio.Event()}

    @probe.tool
    async def hold(key: str) -> str:
        started.append(key)
        await releases[key].wait()
        return key

    @probe.tool
    def heavy() -> str:
        started.append("heavy")
        return "heavy"

    parent = build_public_parent(
        name="probe",
        instructions="",
        limits=limits,
        costs={"heavy": ToolCost(most=cost)},
        merged_names={},
        next_line=NextLine(offer=_carried),
        call_limit_s=5,
    )
    parent.mount(probe)
    mcp_auth.apply_gate(parent, token=TOKEN, disabled=False)
    return public_http_app(parent), started, releases


async def test_a_call_holds_the_slots_its_cost_names_or_none(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """With two slots, a call costing two refuses while a unit call runs, and runs
    once it ends."""
    limits = PublicLimits.from_settings(Settings(mcp_api_token=TOKEN, combined_mcp_max_in_flight=2))
    app, started, releases = _costed_parent(limits, AdmissionCost(slots=2))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        unit = asyncio.create_task(client.call_tool("hold", {"key": "unit"}))
        await until(lambda: started == ["unit"])
        refused = await client.call_tool("heavy", {}, raise_on_error=False)
        count_while_refused = limits.in_flight.count
        releases["unit"].set()
        await unit
        admitted = await client.call_tool("heavy", {}, raise_on_error=False)

    assert envelope_of(refused)["code"] == "rate_limited"
    assert count_while_refused == 1
    assert admitted.content[0].text == "heavy"
    assert started == ["unit", "heavy"]
    assert limits.in_flight.count == 0


async def test_a_call_draws_the_tokens_its_cost_names_or_none(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
) -> None:
    """From a bucket of three, after one unit call, a call costing three is refused and
    draws nothing, so two more unit calls still run."""
    limits = PublicLimits.from_settings(
        Settings(mcp_api_token=TOKEN, combined_mcp_requests_per_s=0.001, combined_mcp_burst=3)
    )
    app, started, releases = _costed_parent(limits, AdmissionCost(tokens=3))
    releases["unit"].set()

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, "/", token=TOKEN)) as client,
    ):
        answers = [
            await client.call_tool(name, arguments, raise_on_error=False)
            for name, arguments in (
                ("hold", {"key": "unit"}),
                ("heavy", {}),
                ("hold", {"key": "unit"}),
                ("hold", {"key": "unit"}),
            )
        ]

    assert [answer.is_error for answer in answers] == [False, True, False, False]
    assert envelope_of(answers[1])["code"] == "rate_limited"
    assert started == ["unit", "unit", "unit"]


@pytest.mark.parametrize(
    ("cost", "named"),
    [
        (AdmissionCost(slots=3), "combined_mcp_max_in_flight (2)"),
        (AdmissionCost(tokens=4), "combined_mcp_burst (3)"),
    ],
)
def test_a_cost_that_can_never_fit_refuses_startup_naming_the_tool(
    cost: AdmissionCost, named: str
) -> None:
    limits = PublicLimits.from_settings(
        Settings(mcp_api_token=TOKEN, combined_mcp_max_in_flight=2, combined_mcp_burst=3)
    )

    with pytest.raises(ValueError, match="tool 'heavy'") as raised:
        _costed_parent(limits, cost)

    assert named in str(raised.value)


def test_a_call_priced_over_its_tools_most_raises() -> None:
    cost = ToolCost(most=AdmissionCost(slots=2), of=lambda arguments: AdmissionCost(slots=3))

    with pytest.raises(ValueError, match="over its tool's most"):
        cost({})


def test_an_admission_cost_takes_at_least_one_of_each() -> None:
    with pytest.raises(ValueError, match="at least one of each"):
        AdmissionCost(slots=0)


@pytest.mark.parametrize("limit_s", [EXTERNAL_CALL_LIMIT_S, 30.0, 17.0, 2.5])
def test_a_call_budget_never_outlasts_the_servers_call_limit(limit_s: float) -> None:
    """The budget a call runs under ends before the limit that cancels the call, however
    short the limit, and still shares its time out: pre-mint work leaves room for a mint,
    which leaves the post-mint share."""
    budget = ExternalCallBudget(deadline_s=external_deadline_s(limit_s))._budget

    assert budget.deadline_s is not None
    assert budget.deadline_s <= limit_s
    assert budget.deadline_s > budget.pre_mint_reserve_s
    assert budget.mint_timeout_s >= budget.min_mint_timeout_s
    assert budget.mint_timeout_s + budget.post_mint_reserve_s <= budget.deadline_s


@pytest.mark.parametrize("limit_s", [0.0, -1.0])
def test_a_server_with_no_call_limit_to_budget_is_refused_when_it_is_built(limit_s: float) -> None:
    """No budget fits a limit that is not positive, so building the server raises."""
    with pytest.raises(ValueError):
        build_combined_mcp(settings=Settings(), call_limit_s=limit_s)
