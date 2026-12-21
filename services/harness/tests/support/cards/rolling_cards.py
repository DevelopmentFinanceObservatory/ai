"""Rolling-card fixtures: the platform stand-in, replays and window definitions."""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
from common.apis.client import LiveApisClient
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.service.call_limit import CallDeadline
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.get_data.version_path import RootRead
from harness.cards.rolling.recipe_replay import Pending, Refused, Replayed
from testkit import v2_contract
from testkit.stub_transport import StubTransport

from ..replay_support import REPORTERS, STAT_VAR, reporter_frame, yearly
from .recipe_replay import Scene

FRANCE, BRITAIN, AMERICA = REPORTERS

# The growth frame's view: one row for each reporter.
VIEW = {
    "dimensions": [
        {"name": "stat_var", "plural": False, "values": [STAT_VAR], "total_count": 1},
        {"name": "reporter", "plural": True, "values": list(REPORTERS), "total_count": 3},
    ]
}


# A dataset version's manifest as dfo-apis served one: the `Manifest` every materialising
# door answers, `GET /api/datasets/{spec_id}/{content_version}` included.
_RECORDED_MANIFEST: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "studio" / "mint_manifest_recent_years.json"
    ).read_text()
)


class WindowDefinitions:
    """A definition store holding, under every `spec_id`, an identity stating `window`
    (none when `None`), or holding nothing when `held` is false."""

    def __init__(self, window: Mapping[str, Any] | None, *, held: bool = True) -> None:
        self.window = window
        self.held = held
        self.reads: list[str] = []

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        self.reads.append(spec_id)
        if not self.held:
            return None
        identity = {} if self.window is None else {"requested_window": dict(self.window)}
        return StoredDefinition(
            spec_id=spec_id,
            schema_version=schema_version,
            canonical_bytes=json.dumps(identity).encode(),
        )


def apis_definitions(
    window: Mapping[str, Any] | None, *, held: bool = True, asked: list[str] | None = None
) -> LiveApisClient:
    """A dfo-apis client whose `GET /api/datasets/{spec_id}/{content_version}/definition`
    answers the recorded manifest's definition under that id stating `window` (none when `None`),
    or refuses `snapshot_not_found` when `held` is false. Its `/v2` dataset route
    (`GET /v2/datasets/{id}`) refuses `dataset_unknown`: the ids are identity version 1
    ids its id map holds no dataset for. Its version route under a dataset
    (`.../versions/{cv}`) refuses `not_found`, the code that route lists. Each path asked is added to `asked`."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if asked is not None:
            asked.append(request.url.path)
        if request.url.path.startswith("/v2/datasets/"):
            code = "not_found" if "/versions/" in request.url.path else "dataset_unknown"
            return v2_contract.problem_response(code, detail="no dataset")
        _, _, _, spec_id, content_version, _ = request.url.path.split("/")
        if not held:
            problem = {"code": "snapshot_not_found", "retryable": False, "detail": spec_id}
            return httpx2.Response(404, json=problem)
        manifest = copy.deepcopy(_RECORDED_MANIFEST)
        manifest["content_version"] = content_version
        identity = manifest["definition"]["identity"]
        identity.pop("requested_window")
        if window is not None:
            identity["requested_window"] = dict(window)
        manifest["definition"]["spec_id"] = spec_id
        return httpx2.Response(
            200,
            json={
                "schema_version": 1,
                "spec_id": spec_id,
                "content_version": content_version,
                "definition": manifest["definition"],
            },
        )

    return LiveApisClient(
        base_url="http://apis.test",
        transport=StubTransport(answer, apis="http://apis.test"),
        max_attempts=1,
    )


@asynccontextmanager
async def one_reporter_ahead(runner: Any) -> AsyncIterator[Scene]:
    """A scene over a store of its own whose dataset has France alone at 2023, on
    the replayed runner `runner` (`conftest.runner`)."""
    store = InMemoryMaterialisationStore()
    set_store(store)
    made = Scene(store, runner)
    made.dataset.serve(
        reporter_frame(
            {
                FRANCE: yearly(range(2019, 2024), start=100.0),
                BRITAIN: yearly(range(2019, 2023), start=200.0),
                AMERICA: yearly(range(2019, 2023), start=300.0),
            }
        )
    )
    try:
        yield made
    finally:
        set_store(None)


class Replays:
    """`RollingCards`' replay interface over the scene, keeping each call's populations
    and surface."""

    def __init__(self, scene: Scene) -> None:
        self._scene = scene
        self.populations: list[Sequence[Mapping[str, Any]]] = []
        self.surfaces: list[str] = []

    async def __call__(
        self,
        recipe: Mapping[str, Any],
        *,
        deadline: CallDeadline,
        surface: str,
        populations: Sequence[Mapping[str, Any]],
        minted: Sequence[RootRead | None],
    ) -> Replayed | Pending | Refused:
        self.populations.append(populations)
        self.surfaces.append(surface)
        return await self._scene.replay(
            recipe, deadline=deadline, surface=surface, populations=populations, minted=minted
        )


class Platform:
    """What `admit` reads from the presentation service: every frame's view, and
    the stored intent of each component."""

    def __init__(self, stored: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        self._stored = stored or {}
        self.stored_reads: list[str] = []
        self.requested_window: Mapping[str, Any] | None = None

    async def window(self, frame_ref: Mapping[str, Any]) -> Mapping[str, Any] | None:
        del frame_ref
        return self.requested_window

    async def view(self, frame_ref: Mapping[str, Any]) -> Mapping[str, Any]:
        del frame_ref
        return VIEW

    async def stored(self, component_id: str) -> Mapping[str, Any] | None:
        self.stored_reads.append(component_id)
        return self._stored.get(component_id)
