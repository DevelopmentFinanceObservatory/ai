"""The two public parents: `/mcp/` and `/mcp/v2/` beside it, one set of limits.

Every test runs presentation-mcp against the recorded release, in place of apis, so
the public list holds `write_component` at its deployed size.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, override

import httpx2
import pytest
import tiktoken
from common import auth as mcp_auth
from common.materialisation import FrameRef, MintRecord
from common.materialisation import get_store as get_frame_store
from common.next_moves import MOVES_META_KEY
from data_mcp import client_holder, get_data_tool, search_tool
from data_mcp.client import UpstreamClient
from data_mcp.definition_store import InMemoryDefinitionStore, StoredDefinition, set_store
from data_mcp.definition_store.identity import canonicalize
from data_mcp.frame_materialisation import (
    MaterialisationOutcome,
    _read_outcome,
    frame_from_parquet_bytes,
)
from data_mcp.settings import Settings as DataMcpSettings
from fastmcp import Client, FastMCP
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.tools.base import ToolResult
from harness.mcp_v2.catalogue import compact_json
from harness.mcp_v2.server import FACETS_DESCRIPTION
from harness.next_line import NextLine, catalogue_offer, listed_catalogue
from harness.public_parent import (
    AdmissionCost,
    PublicLimits,
    ToolCost,
    build_public_parent,
    public_http_app,
    public_tool,
)
from harness.server import create_app
from harness.settings import Settings
from presentation_mcp import server as presentation_server

from .test_combined_mcp import (
    _CLIENT_TIMEOUT_S,
    _RECORDED_RELEASE,
    CONTRADICTORY_GET_DATA,
    REVISIONS,
    TOKEN,
    _envelope,
    _minted_with_a_scalar_rank_by,
    _StubPlatform,
    _until,
)

COMBINED = "/mcp/"
V2 = "/mcp/v2/"
# The tools v2 serves itself, which `/mcp/` lists in another form or not at all.
_V2_OWN = ("chart", "describe", "run_steps")

# `/mcp/`'s `initialize` instructions and `tools/list`, recorded from the revision
# before `/mcp/v2/` was added, as a 2025-11-25 client receives them.
_RECORDED_SURFACE = Path(__file__).parent / "fixtures" / "combined_mcp_surface.json"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("DATA_MCP_URL", "ANALYSIS_MCP_URL", "PRESENTATION_MCP_URL", "DATABASE_URL", "PORT"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _recorded_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    release = json.loads(_RECORDED_RELEASE.read_text())

    class _RecordedPlatform(_StubPlatform):
        @override
        async def release(self) -> dict[str, Any]:
            return release

    monkeypatch.setattr(presentation_server, "PlatformAssembler", _RecordedPlatform)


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


@REVISIONS
async def test_mcp_lists_and_announces_what_it_did_before_v2(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """The 2026-07-28 client orders a schema's keys its own way, so its list is
    compared as JSON values; the 2025-11-25 client's is compared as serialised."""
    recorded = json.loads(_RECORDED_SURFACE.read_text())
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client,
    ):
        assert client.protocol_version == revision
        surface = await _surface(client, mode=mode)

    assert surface == recorded
    if mode == "legacy":
        assert json.dumps(surface) == json.dumps(recorded)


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


@REVISIONS
async def test_v2_lists_its_tools_as_mcp_lists_them_and_serves_no_other(
    mode: str,
    revision: str,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with running_lifespan(app):
        async with Client(mounted_mcp_transport(app, V2, token=TOKEN), mode=mode) as client:
            assert client.protocol_version == revision
            v2 = await _surface(client, mode=mode)
            hidden = await client.call_tool(
                "aggregate", {"frame_ref": {"spec_id": "spec_1"}}, raise_on_error=False
            )
        async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN), mode=mode) as client:
            combined = await _surface(client, mode=mode)

    listed = [tool["name"] for tool in v2["tools"]]
    assert sorted(listed) == sorted([*_V2_OWN, "export_data", "get_data", "get_skill", "search"])
    # Every tool but the ones v2 serves itself is listed with `/mcp/`'s name, title,
    # annotations and arguments, and shorter descriptions.
    combined_tools = {tool["name"]: tool for tool in combined["tools"]}
    shared = [tool for tool in v2["tools"] if tool["name"] not in _V2_OWN]
    assert [_without_descriptions(tool) for tool in shared] == [
        _without_descriptions(combined_tools[tool["name"]]) for tool in shared
    ]
    for tool in shared:
        on_mcp = combined_tools[tool["name"]]
        assert len(tool["description"]) < len(on_mcp["description"]), tool["name"]
        assert len(json.dumps(tool["inputSchema"])) < len(json.dumps(on_mcp["inputSchema"]))
    get_data = next(tool for tool in shared if tool["name"] == "get_data")
    facets = get_data["inputSchema"]["properties"]["scope"]["properties"]["facets"]
    assert facets["description"] == FACETS_DESCRIPTION
    assert set(re.findall(r"`(\w+)`", v2["instructions"])) == set(listed)
    assert _envelope(hidden) == {
        "code": "tool_not_found",
        "retry_mode": "correct_and_retry",
        "fix": {
            "tools": [
                "chart",
                "describe",
                "export_data",
                "get_data",
                "get_skill",
                "run_steps",
                "search",
            ]
        },
    }


# The `/mcp/v2/` surface a client reads before its first call, in o200k tokens, as a
# 2025-11-25 client receives it: the compact JSON of the whole `tools/list`, titles and
# annotations included, and the server instructions, each with its own bound.
V2_TOOLS_TOKEN_BOUND = 4_200
V2_INSTRUCTIONS_TOKEN_BOUND = 250


async def test_the_served_v2_surface_stays_within_its_token_bound(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    encoding = tiktoken.get_encoding("o200k_base")
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, V2, token=TOKEN)) as client,
    ):
        surface = await _surface(client, mode="legacy")

    counted = {tool["name"]: len(encoding.encode(compact_json(tool))) for tool in surface["tools"]}
    counted["instructions"] = len(encoding.encode(surface["instructions"]))
    tools = len(encoding.encode(compact_json(surface["tools"])))

    assert tools <= V2_TOOLS_TOKEN_BOUND, (tools, counted)
    assert counted["instructions"] <= V2_INSTRUCTIONS_TOKEN_BOUND, counted


async def test_a_bare_v2_path_redirects_to_its_endpoint(pg_database_url: str) -> None:
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token=TOKEN))

    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://test"
    ) as http:
        response = await http.post("/mcp/v2?x=1", json={})

    assert response.status_code == 307
    assert response.headers["location"] == "http://test/mcp/v2/?x=1"


# Search's reading of a question that asks what DFO holds: no parts, so nothing to
# register.
_CATALOGUE = {
    "schema_version": 1,
    "kind": "catalogue",
    "query_echo": {"entry_path": "parsed", "extract_skipped": False},
    "diagnostics": {"engine_build": "test", "trace_id": "trace-1", "warnings": []},
    "scope": {"place": {"ref": "country/KEN", "label": "Kenya"}},
}


async def test_a_search_and_a_get_data_run_through_v2(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """`get_data`'s v2 line offers `top_n` from the facts the frame's own file states in
    dfo-apis' snapshot, read through its mint record, the facts `top_n` itself reads."""
    manifest, frame = _minted_with_a_scalar_rank_by()
    identity = manifest["definition"]["identity"]
    spec_id = manifest["definition"]["spec_id"]
    ref = FrameRef.model_construct(spec_id=spec_id, content_version=manifest["content_version"])
    snapshot = f"/api/datasets/{spec_id}/{manifest['content_version']}"
    digest = "sha256:" + "d" * 64
    requested: list[str] = []

    async def materialise(**_: Any) -> MaterialisationOutcome:
        outcome = _read_outcome(frame_from_parquet_bytes(frame), ref=ref, attempts=1)
        return dataclasses.replace(outcome, frame_ref=ref)

    def handler(request: httpx2.Request) -> httpx2.Response:
        requested.append(request.url.path)
        if request.url.path == "/api/search/resolve":
            return httpx2.Response(200, json=_CATALOGUE)
        if request.url.path == "/api/datasets":
            return httpx2.Response(200, json=manifest)
        if request.url.path == snapshot:
            entry = {"artifact_digest": digest, "move_facts": manifest["move_facts"]}
            return httpx2.Response(200, json={"artifacts": [entry]})
        return httpx2.Response(404, json={})

    monkeypatch.setattr(get_data_tool, "materialise_and_register", materialise)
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
            async with Client(mounted_mcp_transport(app, V2, token=TOKEN)) as client:
                searched = await client.call_tool(
                    "search", {"parts": [{"variable": "what data do you have"}]}
                )
                fetched = await client.call_tool("get_data", {"spec_id": spec_id})
            async with Client(mounted_mcp_transport(app, COMBINED, token=TOKEN)) as client:
                fetched_on_mcp = await client.call_tool("get_data", {"spec_id": spec_id})
        finally:
            client_holder.set_client(None)

    assert requested[:2] == ["/api/search/resolve", "/api/datasets"]
    assert snapshot in requested
    assert searched.content[0].text.startswith(
        "Search read this question as asking what data DFO holds"
    )
    assert fetched.is_error is False
    assert spec_id in fetched.content[0].text
    # Each answer is shaped as `/mcp/` shapes it: the digest, no structured content.
    assert (searched.structured_content, fetched.structured_content) == (None, None)
    # `/mcp/` offers the frame's moves as analysis tools, v2 as `run_steps` operations. Neither
    # parent passes the moves on.
    assert fetched_on_mcp.content[0].text.rpartition("\n\n")[2] == (
        "Next: rank, share_of, filter, write_component"
    )
    assert fetched.content[0].text.rpartition("\n\n")[2] == "Next: top_n, share_of, filter, chart"
    assert MOVES_META_KEY not in (fetched.meta or {})
    assert MOVES_META_KEY not in (fetched_on_mcp.meta or {})


@pytest.fixture
def held_searches(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[list[str], asyncio.Event]]:
    """Every `search` waits for the event before Search answers it, and records its
    start."""
    started: list[str] = []
    release = asyncio.Event()

    async def held(wire: Mapping[str, Any], **_: Any) -> ToolResult:
        started.append(json.dumps(wire))
        await release.wait()
        return ToolResult(content="held")

    monkeypatch.setattr(search_tool, "resolve_and_register", held)
    yield started, release
    release.set()


@pytest.mark.parametrize(("holder", "refused"), [(COMBINED, V2), (V2, COMBINED)])
async def test_one_in_flight_cap_covers_both_parents(
    holder: str,
    refused: str,
    held_searches: tuple[list[str], asyncio.Event],
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """Two calls on one parent fill a cap of two, the least `run_steps` builds with."""
    started, release = held_searches
    app = create_app(
        settings=Settings(
            database_url=pg_database_url, mcp_api_token=TOKEN, combined_mcp_max_in_flight=2
        )
    )
    search = {"parts": [{"variable": "aid"}]}

    async with (
        running_lifespan(app),
        Client(mounted_mcp_transport(app, holder, token=TOKEN)) as first,
        Client(
            mounted_mcp_transport(app, refused, token=TOKEN), timeout=_CLIENT_TIMEOUT_S
        ) as second,
    ):
        held = [
            asyncio.create_task(first.call_tool("search", search, raise_on_error=False))
            for _ in range(2)
        ]
        await _until(lambda: len(started) == 2)
        answer = await second.call_tool("search", search, raise_on_error=False)
        release.set()
        await asyncio.gather(*held)

    assert _envelope(answer) == {
        "code": "rate_limited",
        "retry_mode": "retry_after_delay",
        "fix": {"max_in_flight": 2},
        "retry_after_s": 5.0,
    }
    assert len(started) == 2


async def test_one_token_bucket_covers_both_parents(
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., StreamableHttpTransport],
    pg_database_url: str,
) -> None:
    """A bucket of twelve, the least `run_steps` builds with, that refills once in
    1000 s admits six calls on each parent, alternating, and then none on either."""
    app = create_app(
        settings=Settings(
            database_url=pg_database_url,
            mcp_api_token=TOKEN,
            combined_mcp_requests_per_s=0.001,
            combined_mcp_burst=12,
        )
    )

    codes = []
    async with running_lifespan(app):
        clients = {
            path: Client(mounted_mcp_transport(app, path, token=TOKEN)) for path in (COMBINED, V2)
        }
        async with clients[COMBINED], clients[V2]:
            for path in (COMBINED, V2) * 7:
                result = await clients[path].call_tool(
                    "get_data", CONTRADICTORY_GET_DATA, raise_on_error=False
                )
                codes.append(_envelope(result)["code"])

    assert codes == ["request_invalid"] * 12 + ["rate_limited"] * 2


def _no_catalogue_line(parent: FastMCP) -> NextLine:
    return NextLine(
        surface="probe", offer=catalogue_offer(listed_catalogue(parent, public=public_tool))
    )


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
        surface="probe",
        instructions="",
        limits=limits,
        costs={"heavy": ToolCost(most=cost)},
        merged_names={},
        next_line=_no_catalogue_line,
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
        await _until(lambda: started == ["unit"])
        refused = await client.call_tool("heavy", {}, raise_on_error=False)
        count_while_refused = limits.in_flight.count
        releases["unit"].set()
        await unit
        admitted = await client.call_tool("heavy", {}, raise_on_error=False)

    assert _envelope(refused)["code"] == "rate_limited"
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
    assert _envelope(answers[1])["code"] == "rate_limited"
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
