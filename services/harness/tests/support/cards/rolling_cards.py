"""Rolling-card fixtures: the frames, the platform stand-in and window definitions."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx2
from common.apis.client import LiveApisClient
from common.service.caller import CALLER_PRINCIPAL_HEADER, SURFACE_HEADER, vouched_caller_headers
from data_mcp.definitions.protocol import StoredDefinition
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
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
