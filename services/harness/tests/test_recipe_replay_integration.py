"""The replayer against the real services: a recipe built by tool calls on one
dataset version is replayed after the dataset moves.

`get_data`, `filter`, `growth` and `resolve_anchor` run through the mounted
data-mcp and analysis-mcp apps, as in `test_executor_integration.py`, and the
verbs compute on dfo-apis' analysis runner, replayed from its recorded answers
(`conftest.runner`), which stores each frame with its recipe. The replay mints
its root through data-mcp's `mint_recorded_root`, whose upstream is a canned
apis mint with the artifact fetch patched at the function nothing threads a
transport into, and reads recipes and replay keys from a fake apis that defers
to the runner for the frames it stored, so no socket opens.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from typing import Any

import pytest
from common.call_limit import CallDeadline
from common.materialisation import FrameRef, get_store
from compiler.surface import McpSurface, ToolCallResult
from data_mcp import client_holder, frame_materialisation
from data_mcp.definition_store import InMemoryDefinitionStore, StoredDefinition
from data_mcp.definition_store import set_store as set_definition_store
from harness.recipe_replay import Pending, Refused, Replayed, replay_recipe
from harness.server import create_app
from harness.settings import ANALYSIS_MCP_MOUNT_PATH, DATA_MCP_MOUNT_PATH, Settings
from planner.workflow import ToolId

from .replay_support import (
    FIRST,
    REPORTERS,
    SECOND,
    SECOND_VALUES,
    SPEC,
    FakeApis,
    Upstream,
    data_mcp_client,
    pair,
    yearly,
)
from .runner_frames import result_table

_KEPT = ["dcid:FRA", "dcid:GBR"]
_LATEST = {"anchor": "latest", "offset": 0, "rule": "half1"}
_POPULATIONS = [{"spec_id": SPEC, "bindings": {}}]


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


class Services:
    """The mounted services' tools, the canned upstream, and the apis service's publish door."""

    def __init__(self, surface: McpSurface, upstream: Upstream, runner: Any) -> None:
        self.surface = surface
        self.upstream = upstream
        self.apis = FakeApis(runner)
        self.verbs: list[tuple[str, dict[str, Any]]] = []

    async def call(self, server: str, name: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        result = await self.surface.call_tool(
            tool=ToolId(server=server, name=name), arguments=arguments
        )
        assert result.is_error is False, result.text
        assert result.structured_content is not None
        return result.structured_content

    async def analysis(self, *, name: str, arguments: Mapping[str, object]) -> ToolCallResult:
        """The replayer's tool client: analysis-mcp over the surface the executor uses,
        recording each call."""
        self.verbs.append((name, dict(arguments)))
        return await self.surface.call_tool(
            tool=ToolId(server="analysis-mcp", name=name), arguments=arguments
        )

    async def published(self, content: Mapping[str, Any]) -> tuple[FrameRef, dict[str, Any]]:
        """The frame a verb answered with, and the recipe the runner stored with it."""
        ref = FrameRef(spec_id=content["spec_id"], content_version=content["content_version"])
        recipe = await self.apis.held_recipe(pair(ref))
        assert recipe is not None
        return ref, recipe

    async def replay(self, recipe: Mapping[str, Any]) -> Replayed | Pending | Refused:
        async with self.apis.client() as client:
            return await replay_recipe(
                recipe,
                deadline=CallDeadline.after(40.0),
                call_tool=self.analysis,
                store=get_store(),
                apis=client,
                surface="studio",
            )

    def called(self, name: str) -> list[dict[str, Any]]:
        return [arguments for verb, arguments in self.verbs if verb == name]

    async def growth_of(self, frame: FrameRef) -> dict[str, float]:
        rows = (await result_table(frame)).to_pylist()
        return {row["reporter"]: row["value"] for row in rows}


@pytest.fixture
async def services(
    monkeypatch: pytest.MonkeyPatch,
    running_lifespan: Callable[..., Any],
    mounted_mcp_transport: Callable[..., Any],
    runner: Any,
    pg_database_url: str,
) -> AsyncIterator[Services]:
    upstream = Upstream()
    monkeypatch.setattr(frame_materialisation, "_fetch_artifact_bytes", upstream.fetch)
    client_holder.set_client(data_mcp_client(upstream.handler))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))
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
        made = Services(surface, upstream, runner)
        yield made
        await surface.aclose()


@pytest.fixture
def definitions() -> Iterator[InMemoryDefinitionStore]:
    """An empty definition store, put back to none after the test."""
    held = InMemoryDefinitionStore()
    set_definition_store(held)
    yield held
    set_definition_store(None)


@pytest.mark.parametrize("flow", [False, True], ids=["place", "flow-definition"])
async def test_a_filter_then_growth_recipe_is_replayed_after_its_dataset_moves(
    services: Services, definitions: InMemoryDefinitionStore, flow: bool
) -> None:
    """The replay mints its root with the options the runner recorded, so its recipe
    keeps the stored normal form. With `SPEC` stored as a flow dataset, a root the
    runner recorded with no columns is minted with none."""
    root = (await services.call("data-mcp", "get_data", {"spec_id": SPEC}))["frame_ref"]
    kept = await services.call(
        "analysis-mcp",
        "filter",
        {
            "frame_ref": root,
            "predicates": [{"kind": "category_match", "column": "reporter", "values": _KEPT}],
        },
    )
    original, recipe = await services.published(
        await services.call(
            "analysis-mcp",
            "growth",
            {
                "frame_ref": {key: kept[key] for key in ("spec_id", "content_version")},
                "window_start": "2019",
                "window_end": "2022",
                "entity_by": ["reporter"],
            },
        )
    )
    services.upstream.move(SECOND_VALUES)
    if flow:
        identity = {"entities": {"origin": ["country/FRA"]}}
        await definitions.put_many(
            [
                StoredDefinition(
                    spec_id=SPEC, schema_version=1, canonical_bytes=json.dumps(identity).encode()
                )
            ]
        )
    recorded = recipe["roots"][0]["options"]
    assert "columns" not in recorded

    replayed = await services.replay(recipe)

    assert isinstance(replayed, Replayed), replayed
    assert services.upstream.options[-1] == recorded
    assert replayed.frame != original
    assert replayed.recipe["normal_form_hash"] == recipe["normal_form_hash"]
    assert replayed.recipe["replay_key"] != recipe["replay_key"]
    assert recipe["roots"][0]["dataset"] == {"spec_id": SPEC, "content_version": FIRST}
    assert replayed.recipe["roots"][0]["dataset"] == {"spec_id": SPEC, "content_version": SECOND}
    assert replayed.recipe["anchor"] is None
    # 2019 to 2022 is 100 to 130 in the first version and 150 to 180 in the second.
    assert await services.growth_of(original) == pytest.approx({"dcid:FRA": 30.0, "dcid:GBR": 15.0})
    assert await services.growth_of(replayed.frame) == pytest.approx(
        {"dcid:FRA": 20.0, "dcid:GBR": 10.0}
    )
    assert [name for name, _ in services.verbs] == ["filter", "growth"]

    mints = services.upstream.mints
    again = await services.replay(recipe)

    assert isinstance(again, Replayed)
    assert (again.frame, again.recipe) == (replayed.frame, replayed.recipe)
    # The verbs run again, and the runner answers them from the frames it stored.
    assert [name for name, _ in services.verbs] == ["filter", "growth"] * 2
    # The root is minted again on every replay.
    assert services.upstream.mints == mints + 1


async def test_a_rolling_recipe_keeps_its_latest_year_until_half_the_series_hold_the_next(
    services: Services,
) -> None:
    root = (await services.call("data-mcp", "get_data", {"spec_id": SPEC}))["frame_ref"]
    anchor = await services.call(
        "analysis-mcp", "resolve_anchor", {"populations": _POPULATIONS, "roots": [root]}
    )
    assert anchor["period"] == "2022"
    _, recipe = await services.published(
        await services.call(
            "analysis-mcp",
            "growth",
            {
                "frame_ref": root,
                "window_start": "2019",
                "window_end": "2022",
                "entity_by": ["reporter"],
                "rolling": {
                    "window_start": _LATEST | {"offset": -3},
                    "window_end": _LATEST,
                    "population": _POPULATIONS,
                },
                "anchor_key": anchor["anchor_key"],
            },
        )
    )
    assert recipe["anchor"]["period"] == "2022"
    france, britain, america = REPORTERS

    # One of three reporters holds 2023: under half, so the latest year stands.
    second = services.upstream.move(
        {
            france: yearly(range(2019, 2024), start=150.0),
            britain: yearly(range(2019, 2023), start=300.0),
            america: yearly(range(2019, 2023), start=450.0),
        }
    )
    held = await services.replay(recipe)

    assert isinstance(held, Replayed), held
    assert held.recipe["anchor"]["period"] == "2022"
    assert held.recipe["normal_form_hash"] == recipe["normal_form_hash"]
    assert services.called("resolve_anchor") == [
        {"populations": _POPULATIONS, "roots": [{"spec_id": SPEC, "content_version": second}]}
    ]
    (stood,) = services.called("growth")
    assert (stood["window_start"], stood["window_end"]) == ("2019", "2022")
    assert stood["anchor_key"].startswith("rak_")
    assert await services.growth_of(held.frame) == pytest.approx(
        {france: 20.0, britain: 10.0, america: 3000.0 / 450.0}
    )

    # Two of three hold 2023: at least half, so the window moves a year on, and
    # the reporter without 2023 is named as left out.
    services.verbs.clear()
    services.upstream.move(
        {
            france: yearly(range(2019, 2024), start=150.0),
            britain: yearly(range(2019, 2024), start=300.0),
            america: yearly(range(2019, 2023), start=450.0),
        }
    )
    moved = await services.replay(recipe)

    assert isinstance(moved, Replayed), moved
    assert moved.frame != held.frame
    assert moved.recipe["anchor"]["period"] == "2023"
    assert [series["coordinates"]["reporter"] for series in moved.recipe["anchor"]["left_out"]] == [
        america
    ]
    assert moved.recipe["normal_form_hash"] == recipe["normal_form_hash"]
    (rolled,) = services.called("growth")
    assert (rolled["window_start"], rolled["window_end"]) == ("2020", "2023")
    assert rolled["anchor_key"] != stood["anchor_key"]
    # 2020 to 2023 is 160 to 190 for France and 310 to 340 for Britain.
    assert await services.growth_of(moved.frame) == pytest.approx(
        {france: 3000.0 / 160.0, britain: 3000.0 / 310.0}
    )


async def test_a_rolling_step_is_replayed_with_the_anchor_roots_the_runner_stored(
    services: Services, runner: Any
) -> None:
    """A replay reproduces the recipe it was given: a rolling step the runner stored
    with `anchor_roots` sends them again, and the replayed recipe keeps its
    `normal_form_hash`, which names them."""
    root = (await services.call("data-mcp", "get_data", {"spec_id": SPEC}))["frame_ref"]
    anchor = await services.call(
        "analysis-mcp", "resolve_anchor", {"populations": _POPULATIONS, "roots": [root]}
    )
    _, recipe = await services.published(
        await services.call(
            "analysis-mcp",
            "growth",
            {
                "frame_ref": root,
                "window_start": "2019",
                "window_end": "2022",
                "entity_by": ["reporter"],
                "rolling": {
                    "window_start": _LATEST | {"offset": -3},
                    "window_end": _LATEST,
                    "population": _POPULATIONS,
                },
                "anchor_key": anchor["anchor_key"],
            },
        )
    )
    assert "anchor_roots" in recipe["tree"]
    services.upstream.move(SECOND_VALUES)
    before = len(runner.requests)

    replayed = await services.replay(recipe)

    assert isinstance(replayed, Replayed), replayed
    assert replayed.recipe["normal_form_hash"] == recipe["normal_form_hash"]
    (sent,) = [
        request
        for request in runner.requests[before:]
        if request.get("tree", {}).get("verb") == "growth"
    ]
    assert "anchor_roots" in sent


async def test_a_threshold_saved_over_a_fraction_scaled_growth_refuses_before_any_mint(
    services: Services,
) -> None:
    """A caller that replays a recipe without a replay lookup, as a rolling card does, meets
    the same answer as a share's refresh: `value >= 0.25` saved over a growth recorded as a
    fraction refuses `recipe_outdated` before the replay mints a root or runs a step."""
    root = (await services.call("data-mcp", "get_data", {"spec_id": SPEC}))["frame_ref"]
    grown = await services.call(
        "analysis-mcp",
        "growth",
        {
            "frame_ref": root,
            "window_start": "2019",
            "window_end": "2022",
            "entity_by": ["reporter"],
        },
    )
    _, recipe = await services.published(
        await services.call(
            "analysis-mcp",
            "filter",
            {
                "frame_ref": {key: grown[key] for key in ("spec_id", "content_version")},
                "predicates": [
                    {"kind": "ordered_threshold", "column": "value", "op": "gte", "value": 0.25}
                ],
            },
        )
    )
    engine_version, *versions = recipe["execution_identity"].split("|")
    recorded_before = {
        **recipe,
        "execution_identity": "|".join([engine_version.partition("+")[0], *versions]),
    }
    services.upstream.move(SECOND_VALUES)
    services.verbs.clear()
    mints = services.upstream.mints

    replayed = await services.replay(recorded_before)

    assert isinstance(replayed, Refused), replayed
    assert (replayed.code, replayed.stage) == ("recipe_outdated", "recipe")
    assert (services.verbs, services.upstream.mints) == ([], mints)
