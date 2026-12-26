"""Rolling-card fixtures: the frames, the platform stand-in and window definitions."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any

import httpx2
from common.apis.client import LiveApisClient
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.materialisation.records.record_lookup import reset_record_lookup, set_record_lookup
from common.materialisation.stores.holder import set_store
from common.materialisation.stores.memory import InMemoryMaterialisationStore
from common.materialisation.trace import MaterialisationTrace
from common.service.caller import CALLER_PRINCIPAL_HEADER, SURFACE_HEADER, vouched_caller_headers
from data_mcp.definitions.protocol import StoredDefinition
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from testkit import v2_contract
from testkit.derives import recording
from testkit.identity_v2 import edited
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


def base_definition(window: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """A recorded native dataset definition with the stated window, when one is supplied."""
    held = dict(recording("sources").exchanges[0]["reply"]["body"]["definition"])
    held.pop("window", None)
    if window:
        held["window"] = {
            {"start_year": "from", "end_year": "to"}.get(key, key): value
            for key, value in window.items()
        }
    return held


def apis_definitions(
    window: Mapping[str, Any] | None, *, held: bool = True, asked: list[str] | None = None
) -> LiveApisClient:
    """The native dataset and version routes when the test store misses a definition."""

    def answer(request: httpx2.Request) -> httpx2.Response:
        if asked is not None:
            asked.append(request.url.path)
        parts = request.url.path.removeprefix("/v2/datasets/").split("/")
        assert request.url.path.startswith("/v2/datasets/")
        if len(parts) == 3:
            return httpx2.Response(200, json=v2_contract.version_facts(parts[0], parts[2]))
        assert len(parts) == 1
        if not held:
            return v2_contract.problem_response("dataset_unknown")
        return httpx2.Response(
            200, json=v2_contract.dataset(parts[0], definition=base_definition(window))
        )

    return LiveApisClient(
        base_url="http://apis.test",
        transport=StubTransport(answer, apis="http://apis.test"),
        max_attempts=1,
    )


@asynccontextmanager
async def one_reporter_ahead() -> AsyncIterator[Scene]:
    """Native definitions and version facts over a store with France alone at 2023."""
    store = InMemoryMaterialisationStore()
    set_store(store)
    made = Scene(store)
    made.dataset.serve(
        reporter_frame(
            {
                FRANCE: yearly(range(2019, 2024), start=100.0),
                BRITAIN: yearly(range(2019, 2023), start=200.0),
                AMERICA: yearly(range(2019, 2023), start=300.0),
            }
        )
    )
    client = LiveApisClient(
        base_url="http://apis.test",
        transport=StubTransport(made.answer, apis="http://apis.test"),
        max_attempts=1,
    )
    set_record_lookup(client)
    try:
        yield made
    finally:
        set_store(None)
        await reset_record_lookup()


class Dataset:
    """data-mcp's store of one dataset's frames: each call registers the current frame under
    the current version's pair, with its mint record. `others` holds the frame of any other
    dataset, by spec id."""

    def __init__(self, store: InMemoryMaterialisationStore, *, native: bool = False) -> None:
        self._store = store
        self._native = native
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
            v2_version=self._native,
            dataset_content_version=ref.content_version if self._native else None,
        )
        frame = self.others.get(spec_id, self.frame)
        await self._store.put(ref, frame=frame, trace=trace, writer="test")
        if not self._native:
            count = len(set(frame.table.column("stat_var").to_pylist()))
            await self._store.put_mint_record(
                MintRecord(frame=ref, dataset=ref, options=dict(OPTIONS), stat_var_count=count)
            )
        return ref

    def serve(self, frame: Frame) -> None:
        """Serve `frame` as the dataset's next version, named by its canonical bytes."""
        self.content_version = mint_content_version(frame_sha256=frame_sha256(frame))
        self.frame = frame


class Scene:
    """A native dataset and calculated frames with version facts served from memory."""

    def __init__(self, store: InMemoryMaterialisationStore) -> None:
        self.store = store
        self.dataset = Dataset(store, native=True)
        self.definitions: dict[str, dict[str, Any]] = {}
        self.versions: dict[tuple[str, str], dict[str, Any]] = {}
        self.asked: list[str] = []
        self.failures: dict[str, str] = {}

    def answer(self, request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        self.asked.append(path)
        assert path.startswith("/v2/datasets/")
        if code := self.failures.get(path):
            return v2_contract.problem_response(code)
        _, _, _, dataset, *version = path.split("/")
        if version:
            facts = self.versions.get((dataset, version[1]))
            if facts is None:
                return v2_contract.problem_response("version_unknown")
            return httpx2.Response(
                200, json=v2_contract.version_facts(dataset, version[1], **facts)
            )
        definition = self.definitions.get(dataset)
        if definition is None:
            return v2_contract.problem_response("dataset_unknown")
        kind = "derived" if definition.get("steps") else "base"
        return httpx2.Response(
            200, json=v2_contract.dataset(dataset, kind=kind, definition=definition)
        )

    async def root(self, *, spec_id: str = SPEC) -> FrameRef:
        ref = await self.dataset.store(spec_id)
        self.definitions.setdefault(spec_id, base_definition())
        self.versions.setdefault((spec_id, ref.content_version), {})
        return ref

    async def calculation(
        self,
        roots: Mapping[str, FrameRef],
        steps: list[dict[str, Any]],
        *,
        latest: str | None = None,
    ) -> tuple[FrameRef, dict[str, Any]]:
        dataset = f"spec_{len(self.definitions) + 32:032x}"
        version = f"cv_{len(self.definitions) + 33:032x}"
        definition = edited(
            "groupby-level", inputs={name: ref.spec_id for name, ref in roots.items()}, steps=steps
        )
        facts: dict[str, Any] = {
            "inputs": {name: ref.content_version for name, ref in roots.items()}
        }
        if latest:
            facts["resolved_periods"] = {"period": latest, "rule": "half1", "left_out": []}
        self.definitions[dataset] = definition
        self.versions[(dataset, version)] = facts
        ref = FrameRef(spec_id=dataset, content_version=version)
        trace = MaterialisationTrace(
            upstream_trace={},
            **ref.model_dump(),
            v2_version=True,
            dataset_content_version=version,
            derivation={"inputs": facts["inputs"]},
        )
        await self.store.put(ref, frame=self.dataset.frame, trace=trace, writer="test")
        return ref, definition

    async def growth(
        self, start: int | dict[str, int], end: int | str
    ) -> tuple[FrameRef, dict[str, Any]]:
        root = await self.root()
        return await self.calculation(
            {"in0": root},
            [
                {
                    "as": "out",
                    "input": "in0",
                    "op": "growth",
                    "operation": "relative",
                    "period": {"from": start, "to": end},
                }
            ],
            latest="2022" if end == "latest" else None,
        )

    async def fixed(self) -> tuple[FrameRef, dict[str, Any]]:
        return await self.growth(2019, 2022)

    async def rolling(self) -> tuple[FrameRef, dict[str, Any]]:
        return await self.growth({"latest": -3}, "latest")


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
