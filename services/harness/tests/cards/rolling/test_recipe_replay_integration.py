"""The replayer against the real services: a recipe built by tool calls on one
dataset version is replayed after the dataset moves.

`get_data`, `filter`, `growth` and `resolve_anchor` run on data-mcp and
analysis-mcp in process, as in `test_executor_integration.py`, and the
verbs compute on dfo-apis' analysis runner, replayed from its recorded answers
(`conftest.runner`), which stores each frame with its recipe. The replay reads
its root through data-mcp's `read_recorded_root`, whose upstream is dfo-apis'
`/v2` version routes canned, with the signed storage GET served by
`version_path.storage_transport`, and reads recipes and replay keys from a fake apis that defers
to the runner for the frames it stored, so no socket opens.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from typing import Any

import pytest
import rfc8785
from analysis_mcp.server import mcp as analysis_mcp
from common.apis.derived_replay import ANALYSIS_PATH
from common.materialisation.frame_ref import FrameRef
from common.materialisation.stores.holder import get_store
from common.service.call_limit import CallDeadline
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.server import mcp as data_mcp
from data_mcp.upstream import holder as client_holder
from harness.agents.host.surface import child_executor
from harness.cards.rolling.recipe_replay import Pending, Refused, Replayed, replay_recipe
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolCallResult
from harness.server import create_app
from harness.settings import Settings
from testkit.env import clean_env

from ...support.replay_support import (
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
from ...support.runner_frames import result_table

_KEPT = ["dcid:FRA", "dcid:GBR"]
_LATEST = {"anchor": "latest", "offset": 0, "rule": "half1"}
_POPULATIONS = [{"spec_id": SPEC, "bindings": {}}]


_clean_env = clean_env(("DATABASE_URL", "PORT"))

# Each recipe here starts from an analysis over a frame `get_data` read from a `/v2`
# version, which analysis-mcp refuses `derived_dataset_unavailable`
# (`analysis_mcp.runner.tree.root_node`) until a route derives from one.
_NEEDS_A_DERIVED_DATASET = pytest.mark.xfail(
    strict=True,
    reason="derived datasets (route 5 derive): analysis over a /v2 version's frame is "
    "refused derived_dataset_unavailable",
)


@pytest.fixture(autouse=True)
async def _reset_data_mcp_client() -> AsyncIterator[None]:
    """`data_mcp.server`'s lifespan leaves `data_mcp.upstream.holder` alone, so a client set
    here would leak into later tests across the whole workspace suite."""
    yield
    client_holder.set_client(None)


class Services:
    """The real services' tools, the canned version routes, and the apis service's publish door."""

    def __init__(self, surface: ParentSurface, upstream: Upstream, runner: Any) -> None:
        self.surface = surface
        self.upstream = upstream
        self.apis = FakeApis(runner)
        self.verbs: list[tuple[str, dict[str, Any]]] = []

    async def call(self, server: str, name: str, arguments: Mapping[str, object]) -> dict[str, Any]:
        result = await self.surface.call_tool(op=name, arguments=arguments)
        assert result.is_error is False, result.text
        assert result.structured_content is not None
        return result.structured_content

    async def analysis(self, *, name: str, arguments: Mapping[str, object]) -> ToolCallResult:
        """The replayer's tool client: analysis-mcp over the surface the executor uses,
        recording each call."""
        self.verbs.append((name, dict(arguments)))
        return await self.surface.call_tool(op=name, arguments=arguments)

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
    runner: Any,
    pg_database_url: str,
) -> AsyncIterator[Services]:
    upstream = Upstream(monkeypatch)
    client_holder.set_client(data_mcp_client(upstream.handler))
    app = create_app(settings=Settings(database_url=pg_database_url, mcp_api_token="test-token"))
    async with running_lifespan(app):
        surface = ParentSurface(servers=(data_mcp, analysis_mcp), executor=child_executor)
        yield Services(surface, upstream, runner)


@pytest.fixture
def definitions() -> Iterator[InMemoryDefinitionStore]:
    """An empty definition store, put back to none after the test."""
    held = InMemoryDefinitionStore()
    set_definition_store(held)
    yield held
    set_definition_store(None)


@pytest.mark.parametrize("flow", [False, True], ids=["place", "flow-definition"])
@_NEEDS_A_DERIVED_DATASET
async def test_a_filter_then_growth_recipe_is_replayed_after_its_dataset_moves(
    services: Services, definitions: InMemoryDefinitionStore, flow: bool
) -> None:
    """The replay reads its root as the runner recorded it, so its recipe keeps the
    stored normal form. With `SPEC` stored as a flow dataset, a root the runner recorded
    with no columns is read without the places' types: its version's CSV file is never
    read."""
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
    assert "csv" not in services.upstream.read
    assert replayed.frame != original
    assert replayed.recipe["normal_form_hash"] == recipe["normal_form_hash"]
    assert replayed.recipe["replay_key"] != recipe["replay_key"]
    assert recipe["roots"][0]["dataset"] == {"spec_id": SPEC, "content_version": FIRST}
    assert replayed.recipe["roots"][0]["dataset"] == {"spec_id": SPEC, "content_version": SECOND}
    assert replayed.recipe["anchor"] is None
    # 2019 to 2022 is 100 to 130 in the first version and 150 to 180 in the second.
    assert await services.growth_of(original) == pytest.approx({"dcid:FRA": 0.3, "dcid:GBR": 0.15})
    assert await services.growth_of(replayed.frame) == pytest.approx(
        {"dcid:FRA": 0.2, "dcid:GBR": 0.1}
    )
    assert [name for name, _ in services.verbs] == ["filter", "growth"]

    requested = services.upstream.version_requests
    again = await services.replay(recipe)

    assert isinstance(again, Replayed)
    assert (again.frame, again.recipe) == (replayed.frame, replayed.recipe)
    # The verbs run again, and the runner answers them from the frames it stored.
    assert [name for name, _ in services.verbs] == ["filter", "growth"] * 2
    # The root's latest version is requested again on every replay.
    assert services.upstream.version_requests == requested + 1


@_NEEDS_A_DERIVED_DATASET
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
        {france: 0.2, britain: 0.1, america: 30.0 / 450.0}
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
        {france: 30.0 / 160.0, britain: 30.0 / 310.0}
    )


@_NEEDS_A_DERIVED_DATASET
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


# France rises 100 -> 131.58 and then 150 -> 197.37, a growth of 0.3158 in each version;
# Britain and the United States rise a tenth.
_GROWING = {
    "dcid:FRA": {"2019": 100.0, "2022": 131.58},
    "dcid:GBR": {"2019": 200.0, "2022": 220.0},
    "dcid:USA": {"2019": 300.0, "2022": 330.0},
}
_GROWN_AGAIN = {
    "dcid:FRA": {"2019": 150.0, "2022": 197.37},
    "dcid:GBR": {"2019": 300.0, "2022": 330.0},
    "dcid:USA": {"2019": 450.0, "2022": 495.0},
}


@_NEEDS_A_DERIVED_DATASET
async def test_a_growth_holds_one_scale_across_its_answer_its_frame_and_a_replayed_filter(
    services: Services, runner: Any
) -> None:
    """A relative growth of 100 to 131.58 is the fraction 0.3158 under `RelativeChange`
    in the runner's summary and in the frame it stored, and the digest reads it as
    +31.6% and says rates are held as fractions. A threshold of `value >= 0.30` saved over it keeps
    France when the recipe is replayed on moved data, and the same filter at `>= 30`
    keeps no row."""
    services.upstream.move(_GROWING)
    root = (await services.call("data-mcp", "get_data", {"spec_id": SPEC}))["frame_ref"]
    answered = await services.surface.call_tool(
        op="growth",
        arguments={
            "frame_ref": root,
            "window_start": "2019",
            "window_end": "2022",
            "entity_by": ["reporter"],
        },
    )
    assert answered.is_error is False, answered.text
    assert answered.structured_content is not None
    grown = FrameRef(
        spec_id=answered.structured_content["spec_id"],
        content_version=answered.structured_content["content_version"],
    )
    # The runner's own answer to the growth, as `runner_replay.request_key` keys it.
    sent = f"{ANALYSIS_PATH} {rfc8785.dumps(runner.requests[-1]).decode()}"
    summary = runner.replies[sent]["body"]["summary"]
    (france,) = [
        growth
        for growth in summary["bounded"]["entity_growths"]
        if growth["entity_key"] == [["reporter", "dcid:FRA"]]
    ]
    cells = {row["reporter"]: row for row in (await result_table(grown)).to_pylist()}

    assert france["growth_rate"] == cells["dcid:FRA"]["value"]
    assert cells["dcid:FRA"]["unit"]["ref"] == "RelativeChange"
    assert cells["dcid:FRA"]["value"] == pytest.approx(0.3158)
    # The digest reads the growth in per cent and states the scale the frame holds it
    # at, so a filter written from the digest compares against the stored fraction.
    lines = answered.text.splitlines()
    assert "  dcid:FRA: +31.6% (+9.59% a year compounded), from US$100.0 to US$131.6" in lines
    assert "Rates are held as fractions, so +31.6% is 0.316." in lines

    kept, recipe = await services.published(
        await services.call(
            "analysis-mcp",
            "filter",
            {
                "frame_ref": {"spec_id": grown.spec_id, "content_version": grown.content_version},
                "predicates": [
                    {"kind": "ordered_threshold", "column": "value", "op": "gte", "value": 0.30}
                ],
            },
        )
    )
    per_cent = await services.call(
        "analysis-mcp",
        "filter",
        {
            "frame_ref": {"spec_id": grown.spec_id, "content_version": grown.content_version},
            "predicates": [
                {"kind": "ordered_threshold", "column": "value", "op": "gte", "value": 30}
            ],
        },
    )
    services.upstream.move(_GROWN_AGAIN)

    replayed = await services.replay(recipe)

    assert isinstance(replayed, Replayed), replayed
    assert replayed.frame != kept
    recorded_keys = {row["reporter"] for row in (await result_table(kept)).to_pylist()}
    replayed_keys = {row["reporter"] for row in (await result_table(replayed.frame)).to_pylist()}
    assert recorded_keys == replayed_keys == {"dcid:FRA"}
    assert per_cent["rows"] == 0
