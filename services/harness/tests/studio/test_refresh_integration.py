"""`POST /api/studio/refresh` against the real services: a card drawn on a
filter-then-growth frame is refreshed after its dataset moves.

The verbs run through analysis-mcp in process on dfo-apis' analysis runner,
replayed from its recorded answers (`conftest.runner`), and the root is read
through data-mcp's `read_recorded_root` from canned `/v2` version routes, as in
`test_recipe_replay_integration.py`. apis is
`live_refresh_support.RecordedApis`, whose answers on the live-refresh routes are
the recorded ones and which reads the recipe of a frame the runner stored from
it, and the store is the in-memory one. No socket opens.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack
from typing import Any

import httpx2
import pytest
from analysis_mcp.runner import derived
from analysis_mcp.runner.derived import RunnerClient, runner_holder
from common.apis.derived_replay import ANALYSIS_PATH
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import DEFAULT_MINT_OPTIONS, MintRecord
from common.materialisation.stores.holder import get_store
from common.service.caller import (
    CALLER_HEADER,
    CALLER_PRINCIPAL_HEADER,
    SURFACE_HEADER,
    TURN_HEADER,
)
from data_mcp.upstream import holder as client_holder
from fastapi import FastAPI
from harness.agents.host.surface import build_studio_surface
from harness.cards.rolling.recipe_replay import Pending, Refused, Replayed, replay_recipe
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.server import create_app
from harness.settings import Settings
from harness.studio.refresh import LiveRefresh
from testkit.env import clean_env
from testkit.stub_transport import StubTransport

from ..support.replay_support import (
    FIRST,
    SECOND,
    SECOND_VALUES,
    SPEC,
    Upstream,
    data_mcp_client,
    pair,
)
from ..support.runner_frames import result_table
from ..support.studio.live_refresh_support import (
    CARD,
    LIVE_PRINCIPAL,
    RECORDED_RENDER,
    RecordedApis,
    refuse_mcp_http,
)

_KEPT = ["dcid:FRA", "dcid:GBR"]
# The headers that name a dfo-apis call's caller.
_IDENTITY = (CALLER_PRINCIPAL_HEADER, SURFACE_HEADER, CALLER_HEADER, TURN_HEADER)
_REDRAWN = {"status": "redrawn", "render": RECORDED_RENDER}


async def _no_token() -> Mapping[str, str]:
    return {}


_clean_env = clean_env(("DATABASE_URL", "PORT"))

# A moved card is replayed on its root's latest `/v2` version (`read_recorded_root`), and
# analysis-mcp refuses a verb over a frame read from a `/v2` version
# `derived_dataset_unavailable` (`analysis_mcp.runner.tree.root_node`).
_REPLAYS_ON_A_V2_VERSION = pytest.mark.xfail(
    strict=True,
    reason="derived datasets (route 5 derive): the replay runs analysis over the root's "
    "latest /v2 version, refused derived_dataset_unavailable",
)


@pytest.fixture(autouse=True)
async def _reset_data_mcp_client() -> AsyncIterator[None]:
    """`data_mcp.server`'s lifespan leaves `data_mcp.upstream.holder` alone, so a client set
    here would leak into later tests across the whole workspace suite."""
    yield
    client_holder.set_client(None)


class Harness:
    """The served app with its in-process tools, the canned version routes, and apis.

    `service` builds a `LiveRefresh` over them as `build_live_refresh` wires the
    served one, on the transport the test runs on, counting the replays and the verb
    calls. Each call is a harness instance of its own: it shares only the store and
    apis with the others.
    """

    def __init__(self, app: FastAPI, settings: Settings, upstream: Upstream, runner: Any) -> None:
        self.app = app
        self.settings = settings
        self.runner = runner
        self.surface = build_studio_surface(settings=settings)
        # The app's own, built from the settings the app was made with.
        self.served: LiveRefresh = app.state.live_refresh
        self.upstream = upstream
        self.apis = RecordedApis(runner)
        self.verbs: list[str] = []
        self.replays = 0

    async def call(self, server: str, name: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        result = await self.surface.call_tool(op=name, arguments=arguments)
        assert result.is_error is False, result.text
        assert result.structured_content is not None
        return result.structured_content

    async def _analysis(self, *, name: str, arguments: Mapping[str, object]) -> ToolCallResult:
        self.verbs.append(name)
        return await self.served.call_tool(name=name, arguments=arguments)

    async def _replay(
        self, recipe: Mapping[str, Any], **arguments: Any
    ) -> Replayed | Pending | Refused:
        self.replays += 1
        return await replay_recipe(recipe, **arguments)

    def service(self, **overrides: Any) -> LiveRefresh:
        options: dict[str, Any] = {
            "apis": self.apis.client(),
            "call_tool": self._analysis,
            "deadline_s": 45.0,
            "requests_per_s": 100.0,
            "burst": 100,
            "max_in_flight": 100,
            "replay": self._replay,
        }
        return LiveRefresh(**(options | overrides))

    async def refresh(
        self, service: LiveRefresh, *, token: str = LIVE_PRINCIPAL
    ) -> httpx2.Response:
        self.app.state.live_refresh = service
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=self.app), base_url="http://harness"
        ) as client:
            return await client.post(
                "/api/studio/refresh",
                json={"component_id": CARD, "revision": 1},
                headers={"Authorization": f"Bearer {token}"},
            )

    async def draw_card(self) -> FrameRef:
        """Compute growth over two of the dataset's reporters, which the runner
        stores with its recipe, and store the card on it. Returns the frame."""
        root = (await self.call("data-mcp", "get_data", {"spec_id": SPEC}))["frame_ref"]
        # The mint record a version 1 `get_data` wrote for the version's canonical frame,
        # as the frames conversion at load carries are held, so analysis derives from it.
        canonical = FrameRef(spec_id=root["spec_id"], content_version=root["content_version"])
        await get_store().put_mint_record(
            MintRecord(frame=canonical, dataset=canonical, options=dict(DEFAULT_MINT_OPTIONS))
        )
        kept = await self.call(
            "analysis-mcp",
            "filter",
            {
                "frame_ref": root,
                "predicates": [{"kind": "category_match", "column": "reporter", "values": _KEPT}],
            },
        )
        grown = await self.call(
            "analysis-mcp",
            "growth",
            {
                "frame_ref": {key: kept[key] for key in ("spec_id", "content_version")},
                "window_start": "2019",
                "window_end": "2022",
                "entity_by": ["reporter"],
            },
        )
        frame = FrameRef(spec_id=grown["spec_id"], content_version=grown["content_version"])
        assert await self.apis.held_recipe(pair(frame)) is not None
        self.apis.store_card(frame)
        self.apis.heads[SPEC] = FIRST
        return frame

    def move_dataset(self) -> None:
        self.upstream.move(SECOND_VALUES)
        self.apis.heads[SPEC] = SECOND

    async def growth_of(self, frame: tuple[str, str]) -> dict[str, float]:
        rows = (
            await result_table(FrameRef(spec_id=frame[0], content_version=frame[1]))
        ).to_pylist()
        return {row["reporter"]: row["value"] for row in rows}


@pytest.fixture
async def harness(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    runner: Any,
    pg_database_url: str,
) -> AsyncIterator[Harness]:
    upstream = Upstream(monkeypatch)
    client_holder.set_client(data_mcp_client(upstream.handler))
    settings = Settings(
        database_url=pg_database_url,
        mcp_api_token="test-token",
        live_refresh_principal=LIVE_PRINCIPAL,
    )
    app = create_app(settings=settings)
    async with running_lifespan(app), AsyncExitStack() as stack:
        refuse_mcp_http(monkeypatch)
        made = Harness(app, settings, upstream, runner)
        stack.push_async_callback(made.served.aclose)
        stack.push_async_callback(made.surface.aclose)
        yield made


async def test_a_card_on_current_data_stands_and_one_with_a_rebuilding_root_waits(
    harness: Harness,
) -> None:
    await harness.draw_card()
    requested = harness.upstream.version_requests

    current = await harness.refresh(harness.service())
    harness.apis.rebuilding[SPEC] = 1.5
    pending = await harness.refresh(harness.service())

    assert (current.status_code, current.json()) == (200, {"status": "current"})
    assert (pending.status_code, pending.json()) == (
        200,
        {"status": "pending", "retry_after_s": 1.5},
    )
    assert (harness.replays, harness.verbs, harness.upstream.version_requests) == (
        0,
        [],
        requested,
    )
    assert harness.apis.calls("/recipes/replays/") == []
    assert harness.apis.calls("/render") == []


@_REPLAYS_ON_A_V2_VERSION
async def test_a_moved_card_is_replayed_once_and_later_requests_render_the_stored_frame(
    harness: Harness,
) -> None:
    original = await harness.draw_card()
    harness.move_dataset()

    first = await harness.refresh(harness.service())

    assert first.status_code == 200
    # The render is apis' recorded answer, member for member and in its order.
    assert first.content == json.dumps(_REDRAWN, ensure_ascii=False, separators=(",", ":")).encode()
    (target,) = harness.apis.rendered_on()
    assert target != pair(original)
    stored, replayed = harness.apis.recipes[pair(original)], harness.apis.recipes[target]
    assert replayed["normal_form_hash"] == stored["normal_form_hash"]
    assert replayed["roots"][0]["dataset"] == {"spec_id": SPEC, "content_version": SECOND}
    # 2019 to 2022 is 150 to 180 for France and 300 to 330 for Britain at the second version.
    assert await harness.growth_of(target) == pytest.approx({"dcid:FRA": 0.2, "dcid:GBR": 0.1})
    assert (harness.replays, harness.verbs) == (1, ["filter", "growth"])

    # The same instance and another one find the frame under its replay key.
    requested = harness.upstream.version_requests
    again = await harness.refresh(harness.service())

    assert again.json() == _REDRAWN
    assert harness.apis.rendered_on() == [target, target]
    assert (harness.replays, harness.verbs) == (1, ["filter", "growth"])
    assert harness.upstream.version_requests == requested


@_REPLAYS_ON_A_V2_VERSION
async def test_a_refresh_names_the_website_on_its_root_read_and_its_verbs(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refresh's run is shared by every request for the card, so its root's version
    request and its verbs name no caller and reach dfo-apis under the website, where the
    share is viewed, with the principal and no caller."""
    await harness.draw_card()
    harness.move_dataset()
    seen: list[httpx2.Request] = []
    runner_seen: list[httpx2.Request] = []

    def recording(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return harness.upstream.handler(request)

    async def recording_runner(request: httpx2.Request) -> httpx2.Response:
        runner_seen.append(request)
        return await harness.runner.handle(request)

    def runner_with_principal() -> RunnerClient:
        return RunnerClient(
            base_url="http://runner.test",
            timeout_s=5.0,
            read_timeout_s=5.0,
            caller_principal="caller-principal",
            auth=_no_token,
            transport=StubTransport(recording_runner, apis=None),
        )

    client_holder.set_client(data_mcp_client(recording, caller_principal="caller-principal"))
    monkeypatch.setattr(derived, "_default_client", runner_with_principal)
    runner_holder.set(None)

    response = await harness.refresh(harness.service())

    assert response.json() == _REDRAWN
    requested = [request for request in seen if request.method == "POST"]
    computes = [
        request
        for request in runner_seen
        if request.method == "POST" and request.url.path == ANALYSIS_PATH
    ]
    assert requested
    assert computes
    for sent in (requested, computes):
        assert {tuple(request.headers.get(name) for name in _IDENTITY) for request in sent} == {
            ("caller-principal", "website", None, None)
        }


@_REPLAYS_ON_A_V2_VERSION
async def test_concurrent_requests_for_a_moved_card_replay_it_once(harness: Harness) -> None:
    await harness.draw_card()
    harness.move_dataset()
    service = harness.service()

    responses = await asyncio.gather(*(harness.refresh(service) for _ in range(5)))

    assert [response.json() for response in responses] == [_REDRAWN] * 5
    assert (harness.replays, harness.verbs) == (1, ["filter", "growth"])
    assert len(harness.apis.rendered_on()) == 1


@_REPLAYS_ON_A_V2_VERSION
async def test_a_deadline_too_short_to_read_the_root_waits_and_the_next_call_redraws(
    harness: Harness,
) -> None:
    await harness.draw_card()
    harness.move_dataset()
    requested = harness.upstream.version_requests

    short = await harness.refresh(harness.service(deadline_s=1.0))

    assert (short.status_code, short.json()["status"]) == (200, "pending")
    assert (harness.verbs, harness.upstream.version_requests) == ([], requested)
    assert harness.apis.calls("/render") == []

    assert (await harness.refresh(harness.service())).json() == _REDRAWN


async def test_a_card_whose_frame_has_no_recipe_and_a_bad_credential_are_refused(
    harness: Harness,
) -> None:
    original = await harness.draw_card()
    harness.move_dataset()
    asked = len(harness.apis.requests)

    unauthorized = await harness.refresh(harness.service(), token="studio-token")

    assert (unauthorized.status_code, unauthorized.json()["code"]) == (401, "unauthorized")
    assert len(harness.apis.requests) == asked

    harness.apis.withhold(pair(original))
    missing = await harness.refresh(harness.service())

    assert (missing.status_code, missing.json()["code"]) == (422, "recipe_missing")
    assert (harness.replays, harness.apis.calls("/frames/refresh")) == (0, [])
