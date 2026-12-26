"""Rolling-card fixtures: the frames, the platform stand-in and window definitions."""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx2
from analysis_mcp.runner import verbs
from common.apis.client import LiveApisClient
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.service.caller import CALLER_PRINCIPAL_HEADER, SURFACE_HEADER, vouched_caller_headers
from data_mcp.definitions.protocol import StoredDefinition
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from fastmcp.tools import ToolResult
from testkit import v2_contract
from testkit.stub_transport import StubTransport

SPEC = "spec_" + "a" * 32
OPTIONS: dict[str, Any] = {"format": "parquet", "bundle": False, "layout": "frame"}
REPORTERS = ("dcid:FRA", "dcid:GBR", "dcid:USA")
STAT_VAR = "dcid:OfficialDevelopmentAssistanceNet_Disbursement"


def reporter_rows(
    values: Mapping[str, Mapping[str, float]], *, stat_var: str = STAT_VAR
) -> list[dict[str, Any]]:
    """One row for each reporter and year of `values`, `{reporter: {year: value}}`."""
    return [
        {
            "stat_var": stat_var,
            "reporter": reporter,
            "time_period": year,
            "value": value,
            "unit": "dcid:USDollar",
        }
        for reporter, by_year in values.items()
        for year, value in by_year.items()
    ]


def reporter_frame(values: Mapping[str, Mapping[str, float]]) -> Frame:
    return Frame.build(role_keys=["reporter"], rows=reporter_rows(values))


def yearly(years: range, *, start: float) -> dict[str, float]:
    """A value for each year of `years`, rising by 10 from `start`."""
    return {str(year): start + 10.0 * index for index, year in enumerate(years)}


# Three reporters, 2019 to 2022, and the same data a year on with other values.
FIRST_VALUES = {
    reporter: yearly(range(2019, 2023), start=100.0 * (index + 1))
    for index, reporter in enumerate(REPORTERS)
}
FIRST = mint_content_version(frame_sha256=frame_sha256(reporter_frame(FIRST_VALUES)))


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
    (`.../versions/{cv}`) refuses `version_unknown`, the code that route lists. Each path asked is added to `asked`."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if asked is not None:
            asked.append(request.url.path)
        if request.url.path.startswith("/v2/datasets/"):
            code = "version_unknown" if "/versions/" in request.url.path else "dataset_unknown"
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


class Dataset:
    """data-mcp's store of one dataset's frames: each call registers the current frame under
    the current version's pair, with its mint record. `others` holds the frame of any other
    dataset, by spec id."""

    def __init__(self, store: InMemoryMaterialisationStore) -> None:
        self._store = store
        self.content_version = FIRST
        self.frame: Frame = reporter_frame(FIRST_VALUES)
        self.others: dict[str, Frame] = {}

    async def store(self, spec_id: str) -> FrameRef:
        ref = FrameRef(spec_id=spec_id, content_version=self.content_version)
        trace = MaterialisationTrace(
            upstream_trace={
                "graph_revision": "rev_test",
                "source_revisions": [{"source": "test", "revision": ref.content_version}],
                "facets": [],
                "conversion": None,
            },
            spec_id=ref.spec_id,
            content_version=ref.content_version,
        )
        frame = self.others.get(spec_id, self.frame)
        await self._store.put(ref, frame=frame, trace=trace, writer="test")
        count = len(set(frame.table.column("stat_var").to_pylist()))
        await self._store.put_mint_record(
            MintRecord(frame=ref, dataset=ref, options=dict(OPTIONS), stat_var_count=count)
        )
        return ref

    def serve(self, frame: Frame) -> None:
        """Serve `frame` as the dataset's next version, named by its canonical bytes."""
        self.content_version = mint_content_version(frame_sha256=frame_sha256(frame))
        self.frame = frame


def _ref(result: ToolResult) -> FrameRef:
    assert result.is_error is False, result.content
    content = result.structured_content
    assert content is not None
    return FrameRef(spec_id=content["spec_id"], content_version=content["content_version"])


# Keeps the last two years to the latest.
_SINCE = {
    "kind": "ordered_threshold",
    "column": "time_period",
    "op": "gte",
    "rolling": {"anchor": "latest", "offset": -1, "rule": "half1"},
}


_KEPT = ["dcid:FRA", "dcid:GBR"]


class Scene:
    """One dataset, and the `ops_` frames dfo-apis' version 1 analysis runner computed of it
    with their recipes."""

    def __init__(self, store: InMemoryMaterialisationStore, runner: Any) -> None:
        self.store = store
        self.dataset = Dataset(store)
        self.runner = runner

    async def root(self, *, spec_id: str = SPEC) -> FrameRef:
        return await self.dataset.store(spec_id)

    async def fixed(self) -> tuple[FrameRef, dict[str, Any]]:
        """A filter to two reporters, then their growth from 2019 to 2022."""
        kept = _ref(
            await verbs.filter_verb(
                frame_ref=(await self.root()).model_dump(),
                predicates=[{"kind": "category_match", "column": "reporter", "values": _KEPT}],
            )
        )
        return await self.stored(
            _ref(
                await verbs.growth(
                    frame_ref=kept.model_dump(),
                    window_start="2019",
                    window_end="2022",
                    entity_by=("reporter",),
                )
            )
        )

    async def rolling(self) -> tuple[FrameRef, dict[str, Any]]:
        """The growth of every reporter over the three years to the latest."""
        root = await self.root()
        populations = [{"spec_id": SPEC, "bindings": {}}]
        anchor = await verbs.resolve_anchor(populations=populations, roots=[root.model_dump()])
        assert anchor.structured_content is not None
        assert anchor.structured_content["period"] == "2022"
        return await self.stored(
            _ref(
                await verbs.growth(
                    frame_ref=root.model_dump(),
                    window_start="2019",
                    window_end="2022",
                    entity_by=("reporter",),
                    rolling={
                        "window_start": {"anchor": "latest", "offset": -3, "rule": "half1"},
                        "window_end": {"anchor": "latest", "offset": 0, "rule": "half1"},
                        "population": populations,
                    },
                    anchor_key=anchor.structured_content["anchor_key"],
                )
            )
        )

    async def since(self, root: FrameRef, *, spec_ids: Sequence[str]) -> FrameRef:
        """The rows of `root` from the year before the latest that the datasets
        `spec_ids` hold, as a rolling filter."""
        populations = [{"spec_id": spec_id, "bindings": {}} for spec_id in spec_ids]
        roots = [(await self.root(spec_id=spec_id)).model_dump() for spec_id in spec_ids]
        anchor = (
            await verbs.resolve_anchor(populations=populations, roots=roots)
        ).structured_content
        assert anchor is not None
        return _ref(
            await verbs.filter_verb(
                frame_ref=root.model_dump(),
                predicates=[{**_SINCE, "value": str(int(anchor["period"]) - 1)}],
                rolling={"population": populations},
                anchor_key=anchor["anchor_key"],
            )
        )

    async def joined(
        self, left: FrameRef, right: FrameRef, *, join_keys: Sequence[str] = ()
    ) -> FrameRef:
        """`left` joined with `right` on `join_keys`, auto-detected when empty."""
        return _ref(
            await verbs.join(
                frame_ref=left.model_dump(),
                right_frame_ref=right.model_dump(),
                join_keys=tuple(join_keys),
            )
        )

    async def stored(self, ref: FrameRef) -> tuple[FrameRef, dict[str, Any]]:
        """`ref` and the recipe the runner stored with it."""
        path = f"/api/datasets/frames/{ref.spec_id}/{ref.content_version}/recipe"
        answer = await self.runner.handle(httpx2.Request("GET", f"http://apis.test{path}"))
        assert answer.status_code == httpx2.codes.OK
        return ref, answer.json()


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


type Wire = tuple[frozenset[tuple[str, str]], ...]


def shared_wire(surface: str) -> Wire:
    """What shared work serving `surface` puts on the wire (`wire_identity`): the
    principal and the surface on an in-process dfo-apis call, and nothing on one
    to a door that names the caller an allowance counts against."""
    return (
        frozenset({(CALLER_PRINCIPAL_HEADER, "p"), (SURFACE_HEADER, surface)}),
        frozenset(),
    )


SHARED_WIRE: Wire = shared_wire("studio")


def wire_identity() -> Wire:
    """The identity headers the current context sends on an in-process dfo-apis
    call of a process holding principal `p`, to a door that only logs the caller
    and to one that names it."""
    return (
        frozenset(vouched_caller_headers("p").items()),
        frozenset(vouched_caller_headers("p", caller_required=True).items()),
    )
