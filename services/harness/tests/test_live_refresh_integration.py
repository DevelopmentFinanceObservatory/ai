"""`POST /api/studio/refresh` against the real services: a card drawn on a
filter-then-growth frame is refreshed after its dataset moves.

The verbs run through the mounted analysis-mcp app on dfo-apis' analysis runner,
replayed from its recorded answers (`conftest.runner`), and the root is minted
through data-mcp's `mint_recorded_root` over a canned mint, as in
`test_recipe_replay_integration.py`. apis is
`live_refresh_support.RecordedApis`, whose answers on the live-refresh routes are
the recorded ones and which reads the recipe of a frame the runner stored from
it, and the store is the in-memory one. No socket opens.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any

import httpx2
import pytest
from common.caller import CALLER_HEADER, CALLER_PRINCIPAL_HEADER, SURFACE_HEADER, TURN_HEADER
from common.materialisation import FrameRef
from compiler.surface import McpSurface, ToolCallResult
from data_mcp import client_holder, frame_materialisation
from fastapi import FastAPI
from harness.live_refresh import LiveRefresh
from harness.recipe_replay import Pending, Refused, Replayed, replay_recipe
from harness.server import create_app
from harness.settings import ANALYSIS_MCP_MOUNT_PATH, DATA_MCP_MOUNT_PATH, Settings
from planner.workflow import ToolId

from .live_refresh_support import CARD, LIVE_PRINCIPAL, RECORDED_RENDER, RecordedApis
from .replay_support import FIRST, SECOND, SECOND_VALUES, SPEC, Upstream, data_mcp_client, pair
from .runner_frames import result_table

_KEPT = ["dcid:FRA", "dcid:GBR"]
# The headers that name a dfo-apis call's caller.
_IDENTITY = (CALLER_PRINCIPAL_HEADER, SURFACE_HEADER, CALLER_HEADER, TURN_HEADER)
_REDRAWN = {"status": "redrawn", "render": RECORDED_RENDER}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("DATA_MCP_URL", "ANALYSIS_MCP_URL", "PRESENTATION_MCP_URL", "DATABASE_URL", "PORT"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
async def _reset_data_mcp_client() -> AsyncIterator[None]:
    """`data_mcp.server`'s lifespan leaves `client_holder` alone, so a client set
    here would leak into later tests across the whole workspace suite."""
    yield
    client_holder.set_client(None)


class Harness:
    """The served app with its mounted tools, the canned mint, and apis.

    `service` builds a `LiveRefresh` over them as `build_live_refresh` wires the
    served one, counting the replays and the verb calls. Each call is a harness
    instance of its own: it shares only the store and apis with the others.
    """

    def __init__(self, app: FastAPI, surface: McpSurface, upstream: Upstream, runner: Any) -> None:
        self.app = app
        self.surface = surface
        self.upstream = upstream
        self.apis = RecordedApis(runner)
        self.verbs: list[str] = []
        self.replays = 0

    async def call(self, server: str, name: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        result = await self.surface.call_tool(
            tool=ToolId(server=server, name=name), arguments=arguments
        )
        assert result.is_error is False, result.text
        assert result.structured_content is not None
        return result.structured_content

    async def _analysis(self, *, name: str, arguments: Mapping[str, object]) -> ToolCallResult:
        self.verbs.append(name)
        return await self.surface.call_tool(
            tool=ToolId(server="analysis-mcp", name=name), arguments=arguments
        )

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

    async def draw_threshold_card(self, verb: str, *, at_least: float) -> FrameRef:
        """Compute `verb` over every reporter of the dataset, a growth from 2019 to 2022 or
        each reporter's share, keep the rows whose value is `at_least` or more, and store
        the card on the result. Returns the frame."""
        root = (await self.call("data-mcp", "get_data", {"spec_id": SPEC}))["frame_ref"]
        arguments: dict[str, Any] = (
            {"window_start": "2019", "window_end": "2022", "entity_by": ["reporter"]}
            if verb == "growth"
            else {"numerator_by": ["reporter"]}
        )
        computed = await self.call("analysis-mcp", verb, {"frame_ref": root, **arguments})
        kept = await self.call(
            "analysis-mcp",
            "filter",
            {
                "frame_ref": {key: computed[key] for key in ("spec_id", "content_version")},
                "predicates": [
                    {"kind": "ordered_threshold", "column": "value", "op": "gte", "value": at_least}
                ],
            },
        )
        frame = FrameRef(spec_id=kept["spec_id"], content_version=kept["content_version"])
        assert await self.apis.held_recipe(pair(frame)) is not None
        self.apis.store_card(frame)
        self.apis.heads[SPEC] = FIRST
        return frame

    def record_before_output_versions(self, frame: FrameRef) -> None:
        """Make the stored recipe of `frame` one the runner recorded before any verb's output
        version moved, as a growth stored as a fraction was: its `engine_version` names no
        verb."""
        recipe = self.apis.recipes[pair(frame)]
        engine_version, *versions = recipe["execution_identity"].split("|")
        assert "+" in engine_version, engine_version
        recipe["execution_identity"] = "|".join([engine_version.partition("+")[0], *versions])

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
    mounted_mcp_transport: Callable[..., Any],
    runner: Any,
    pg_database_url: str,
) -> AsyncIterator[Harness]:
    upstream = Upstream()
    monkeypatch.setattr(frame_materialisation, "_fetch_artifact_bytes", upstream.fetch)
    client_holder.set_client(data_mcp_client(upstream.handler))
    app = create_app(
        settings=Settings(
            database_url=pg_database_url,
            mcp_api_token="test-token",
            live_refresh_principal=LIVE_PRINCIPAL,
        )
    )
    async with running_lifespan(app):
        surface = McpSurface(
            sources={
                "data-mcp": mounted_mcp_transport(
                    app, f"{DATA_MCP_MOUNT_PATH}/mcp", token="test-token"
                ),
                "analysis-mcp": mounted_mcp_transport(
                    app, f"{ANALYSIS_MCP_MOUNT_PATH}/mcp", token="test-token"
                ),
            }
        )
        made = Harness(app, surface, upstream, runner)
        yield made
        await surface.aclose()


async def test_a_card_on_current_data_stands_and_one_with_a_rebuilding_root_waits(
    harness: Harness,
) -> None:
    await harness.draw_card()
    mints = harness.upstream.mints

    current = await harness.refresh(harness.service())
    harness.apis.rebuilding[SPEC] = 1.5
    pending = await harness.refresh(harness.service())

    assert (current.status_code, current.json()) == (200, {"status": "current"})
    assert (pending.status_code, pending.json()) == (
        200,
        {"status": "pending", "retry_after_s": 1.5},
    )
    assert (harness.replays, harness.verbs, harness.upstream.mints) == (0, [], mints)
    assert harness.apis.calls("/recipes/replays/") == []
    assert harness.apis.calls("/render") == []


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
    assert await harness.growth_of(target) == pytest.approx({"dcid:FRA": 20.0, "dcid:GBR": 10.0})
    assert (harness.replays, harness.verbs) == (1, ["filter", "growth"])

    # The same instance and another one find the frame under its replay key.
    mints = harness.upstream.mints
    again = await harness.refresh(harness.service())

    assert again.json() == _REDRAWN
    assert harness.apis.rendered_on() == [target, target]
    assert (harness.replays, harness.verbs) == (1, ["filter", "growth"])
    assert harness.upstream.mints == mints


async def test_a_refresh_names_the_website_on_its_root_mint(harness: Harness) -> None:
    """A refresh's run is shared by every request for the card, so its root mint
    names no caller and reaches dfo-apis under the website, where the share is
    viewed. The mint door only logs the caller, so it takes the principal with
    no caller."""
    await harness.draw_card()
    harness.move_dataset()
    seen: list[httpx2.Request] = []

    def recording(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return harness.upstream.handler(request)

    client_holder.set_client(data_mcp_client(recording, caller_principal="caller-principal"))

    response = await harness.refresh(harness.service())

    assert response.json() == _REDRAWN
    mints = [request for request in seen if request.method == "POST"]
    assert mints
    assert {tuple(request.headers.get(name) for name in _IDENTITY) for request in mints} == {
        ("caller-principal", "website", None, None)
    }


async def test_concurrent_requests_for_a_moved_card_replay_it_once(harness: Harness) -> None:
    await harness.draw_card()
    harness.move_dataset()
    service = harness.service()

    responses = await asyncio.gather(*(harness.refresh(service) for _ in range(5)))

    assert [response.json() for response in responses] == [_REDRAWN] * 5
    assert (harness.replays, harness.verbs) == (1, ["filter", "growth"])
    assert len(harness.apis.rendered_on()) == 1


async def test_a_deadline_too_short_to_mint_waits_and_the_next_call_redraws(
    harness: Harness,
) -> None:
    await harness.draw_card()
    harness.move_dataset()
    mints = harness.upstream.mints

    short = await harness.refresh(harness.service(deadline_s=1.0))

    assert (short.status_code, short.json()["status"]) == (200, "pending")
    assert (harness.verbs, harness.upstream.mints) == ([], mints)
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


async def test_a_threshold_saved_over_a_fraction_scaled_growth_refuses_and_admits_no_row(
    harness: Harness,
) -> None:
    """`value >= 0.25` saved over a growth recorded as a fraction kept France (0.30) alone.
    Replayed step by step on the moved data, the growth writes 20, 10 and 6.7 per cent, so the
    filter would admit every reporter. apis answers the recipe `recipe_outdated` before any
    replay lookup, mint or step, and the card is not redrawn."""
    original = await harness.draw_threshold_card("growth", at_least=0.25)
    harness.record_before_output_versions(original)
    harness.move_dataset()
    mints = harness.upstream.mints

    response = await harness.refresh(harness.service())

    assert (response.status_code, response.json()["code"]) == (422, "recipe_outdated")
    assert (harness.replays, harness.verbs, harness.upstream.mints) == (0, [], mints)
    assert harness.apis.calls("/recipes/replays/") == []
    assert harness.apis.calls("/render") == []


@pytest.mark.parametrize(
    "draw",
    [
        pytest.param(lambda harness: harness.draw_card(), id="growth-alone"),
        pytest.param(
            lambda harness: harness.draw_threshold_card("share_of", at_least=30.0),
            id="threshold-over-a-share",
        ),
    ],
)
async def test_a_recipe_whose_saved_parameters_still_apply_refreshes_though_recorded_before(
    harness: Harness, draw: Callable[[Harness], Any]
) -> None:
    """A growth with no threshold on its value computes at the new scale, and a share writes
    the numbers it wrote before, so each is replayed on the moved data and redrawn."""
    original = await draw(harness)
    harness.record_before_output_versions(original)
    harness.move_dataset()

    response = await harness.refresh(harness.service())

    assert response.json() == _REDRAWN
    assert harness.replays == 1
    (target,) = harness.apis.rendered_on()
    assert target != pair(original)
