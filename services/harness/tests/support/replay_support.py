"""What the `harness.cards.rolling.recipe_replay` and `harness.studio.refresh` tests share:
the apis service's recipe read, replay lookup and versions route as a fake behind
`httpx2.MockTransport`, its `/v2` version routes for one dataset as a canned upstream,
and frames of that dataset at two versions, each version named by the token its
canonical frame mints.
"""

from __future__ import annotations

import io
import json
import os
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx2
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from common.apis.client import PRINCIPAL_HEADER, LiveApisClient
from common.materialisation.frame_ref import FrameRef
from data_mcp.settings import Settings as DataMcpSettings
from data_mcp.upstream.client import DATASETS_PREFIX, GATED_PREFIXES, UpstreamClient
from dfo_analysis_engine.identity.execution_identity import current_execution_identity
from dfo_frame_grammar import Frame, frame_sha256, mint_content_version
from testkit.stub_transport import StubTransport

from .studio.stored_versions import stored_versions

PRINCIPAL = "datasets-principal-7f3a"
SPEC = "spec_" + "a" * 32
OPTIONS: dict[str, Any] = {"format": "parquet", "bundle": False, "layout": "frame"}
REPORTERS = ("dcid:FRA", "dcid:GBR", "dcid:USA")
STAT_VAR = "dcid:OfficialDevelopmentAssistanceNet_Disbursement"

Pair = tuple[str, str]


def pair(ref: FrameRef) -> Pair:
    return ref.spec_id, ref.content_version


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
SECOND_VALUES = {
    reporter: yearly(range(2019, 2024), start=150.0 * (index + 1))
    for index, reporter in enumerate(REPORTERS)
}


def version_of(values: Mapping[str, Mapping[str, float]]) -> str:
    """The `content_version` apis mints for the frame of `values`."""
    return mint_content_version(frame_sha256=frame_sha256(reporter_frame(values)))


FIRST = version_of(FIRST_VALUES)
SECOND = version_of(SECOND_VALUES)


_DESCRIPTION_PATH = re.compile(r"/api/datasets/[^/]+/[^/]+/description")
DATASETS_CAPABILITIES = GATED_PREFIXES[DATASETS_PREFIX]
_RUNNER_REPLIES = Path(__file__).resolve().parents[1] / "fixtures" / "runner_replies.json"
_IDENTITY_FIELDS = ("engine_version", "frame_grammar_version", "reduction_policy_version")


def _recorded_identities(node: object) -> Iterator[tuple[str, ...]]:
    """Every `execution_identity` under `node`, as its three versions in order.
    apis states one as an object or as its pipe-joined canonical string."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key != "execution_identity":
                yield from _recorded_identities(value)
            elif isinstance(value, str):
                yield tuple(value.split("|"))
            else:
                assert set(value) == set(_IDENTITY_FIELDS), value
                yield tuple(value[field] for field in _IDENTITY_FIELDS)
    elif isinstance(node, list):
        for item in node:
            yield from _recorded_identities(item)


def _runner_execution_identity() -> dict[str, str]:
    """The execution identity of the runner `fixtures/runner_replies.json` was
    recorded from. Every reply must name the same one."""
    if os.getenv("RUNNER_RECORD_PACKAGE") == "harness":
        # Before the first answer there is no recorded identity to read.
        return vars(current_execution_identity()).copy()
    identities = set(_recorded_identities(json.loads(_RUNNER_REPLIES.read_text())))
    assert len(identities) == 1, f"{_RUNNER_REPLIES.name} names {sorted(identities)}"
    (identity,) = identities
    return dict(zip(_IDENTITY_FIELDS, identity, strict=True))


RUNNER_EXECUTION_IDENTITY = _runner_execution_identity()


def problem(status: int, code: str, **members: object) -> httpx2.Response:
    return httpx2.Response(
        status,
        json={"code": code, "retryable": False, "detail": "refused", **members},
        headers={"content-type": "application/problem+json"},
    )


def data_mcp_client(
    handler: Callable[[httpx2.Request], httpx2.Response], *, caller_principal: str | None = None
) -> UpstreamClient:
    """data-mcp's upstream client over `handler`, holding `caller_principal` as
    `DFO_CALLER_PRINCIPAL` when one is given.

    A version's description (`GET /api/datasets/{id}/{content_version}/description`)
    answers 404 `not_found`, as apis does for a version stored without a record, so
    `get_data` renders its digest without a description. The Datasets capabilities route
    answers 200, so the client's probe after that 404 finds the surface mounted. Every
    other request reaches `handler`.
    """

    def answer(request: httpx2.Request) -> httpx2.Response:
        path = request.url.path
        if path == DATASETS_CAPABILITIES:
            return httpx2.Response(200, json={})
        if request.method == "GET" and _DESCRIPTION_PATH.fullmatch(path):
            return problem(404, "not_found")
        return handler(request)

    settings = DataMcpSettings(dfo_caller_principal=caller_principal)
    return UpstreamClient(
        settings=settings, transport=StubTransport(answer, apis=settings.dfo_apis_url)
    )


class FakeApis:
    """The apis service's recipe read, replay lookup and versions route over plain dicts.

    `recipes` holds each pair's recipe, `versions` each dataset's listed versions,
    and `enrichment_stamp` the stamp the versions answer lists, none when `None`.

    `runner` is the replayed analysis runner (`conftest.runner`), which stored
    every frame a verb of this test returned with its recipe: a recipe or replay
    key these dicts do not hold is read from it (`held_recipe`, `held_replay`),
    and a recipe it holds is kept in `recipes`. A pair `withhold` names holds no
    recipe. The capabilities document names `execution_identity` as its runner's,
    and no identity when it is `None`.
    """

    def __init__(self, runner: Any = None) -> None:
        self.recipes: dict[Pair, dict[str, Any]] = {}
        self.versions: dict[str, list[dict[str, Any]]] = {}
        self.enrichment_stamp: str | None = None
        self.requests: list[httpx2.Request] = []
        self.runner = runner
        self.withheld: set[Pair] = set()
        self.execution_identity: dict[str, str] | None = dict(RUNNER_EXECUTION_IDENTITY)

    def withhold(self, key: Pair) -> None:
        """Answer `key` as a frame stored without a recipe."""
        self.recipes.pop(key, None)
        self.withheld.add(key)

    async def held_recipe(self, key: Pair) -> dict[str, Any] | None:
        """The recipe of `key`: the one set here, else the one the runner stored."""
        if key in self.withheld:
            return None
        if (
            key not in self.recipes
            and self.runner is not None
            and key in self.runner.stored.values()
        ):
            path = f"/api/datasets/frames/{key[0]}/{key[1]}/recipe"
            answer = await self.runner.handle(httpx2.Request("GET", f"http://apis.test{path}"))
            if answer.status_code == httpx2.codes.OK:
                self.recipes[key] = answer.json()
        return self.recipes.get(key)

    async def held_replay(self, replay_key: str) -> Pair | None:
        """The frame stored under `replay_key`: one set here, else the runner's."""
        held = [pair for pair, recipe in self.recipes.items() if recipe["replay_key"] == replay_key]
        if held:
            return held[0]
        return None if self.runner is None else self.runner.stored.get(replay_key)

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        path = request.url.path
        # The capabilities and versions routes are open to every caller.
        if path == DATASETS_CAPABILITIES:
            return self._capabilities()
        if path.endswith("/versions"):
            return self._versions(path.split("/")[-2])
        if request.headers.get(PRINCIPAL_HEADER) != PRINCIPAL:
            return problem(403, "publish_not_permitted")
        if path.startswith("/api/datasets/recipes/replays/"):
            return await self._replay(path.rsplit("/", 1)[1])
        if path.startswith("/api/datasets/frames/") and path.endswith("/recipe"):
            spec_id, content_version = path.split("/")[-3:-1]
            return await self._recipe((spec_id, content_version))
        raise AssertionError(f"unexpected call to {path}")

    async def _replay(self, replay_key: str) -> httpx2.Response:
        replayed = await self.held_replay(replay_key)
        if replayed is None:
            return problem(404, "recipe_not_found")
        return httpx2.Response(200, json={"spec_id": replayed[0], "content_version": replayed[1]})

    async def _recipe(self, key: Pair) -> httpx2.Response:
        held = await self.held_recipe(key)
        if held is None:
            return problem(404, "recipe_not_found")
        return httpx2.Response(200, json=held)

    def _versions(self, spec_id: str) -> httpx2.Response:
        """The versions answer of `spec_id`, in one page."""
        return httpx2.Response(
            200,
            json={
                "schema_version": 1,
                "spec_id": spec_id,
                "versions": self.versions.get(spec_id, []),
                "next_cursor": None,
                "complete": True,
            }
            | (
                {} if self.enrichment_stamp is None else {"enrichment_stamp": self.enrichment_stamp}
            ),
        )

    def _capabilities(self) -> httpx2.Response:
        """The capabilities document, as public and as long-lived as apis serves it."""
        named = (
            {}
            if self.execution_identity is None
            else {"analysis_execution_identity": self.execution_identity}
        )
        return httpx2.Response(
            200,
            json={"capability_version": "test", **named},
            headers={"cache-control": "public, max-age=300"},
        )

    def client(self) -> LiveApisClient:
        async def no_sleep(_: float) -> None:
            return None

        return LiveApisClient(
            base_url="http://apis.test",
            datasets_principal=PRINCIPAL,
            transport=StubTransport(self, apis="http://apis.test"),
            sleep=no_sleep,
        )


class Upstream:
    """dfo-apis' `/v2` version routes for one dataset (`StoredVersions`): the version
    request answers the facts of `SPEC`'s latest version, and the rows route its files at
    signed storage URLs. `move` stores other rows as the next version.
    `version_requests` counts the version requests (`POST /v2/datasets/{id}/versions`),
    and `read` lists the format of each file the storage GET read, in order."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._versions = stored_versions(monkeypatch)
        self.version_requests = 0
        self.content_version = self.move(FIRST_VALUES)

    @property
    def read(self) -> list[str]:
        return self._versions.read

    def move(self, values: Mapping[str, Mapping[str, float]]) -> str:
        """Store `values` as the latest version, and return its `content_version`, the
        token of its canonical frame (`version_of`)."""
        buf = io.BytesIO()
        pq.write_table(pa.Table.from_pylist(reporter_rows(values)), buf)
        stored = self._versions.add(spec_id=SPEC, frame_file=buf.getvalue(), citation=("OECD DAC",))
        assert stored == version_of(values)
        self.content_version = stored
        return stored

    def handler(self, request: httpx2.Request) -> httpx2.Response:
        answer = self._versions.answer(request)
        assert answer is not None, f"unexpected call to {request.method} {request.url.path}"
        if request.method == "POST":
            self.version_requests += 1
        return answer
