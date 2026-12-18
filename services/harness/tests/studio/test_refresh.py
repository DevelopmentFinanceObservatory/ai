"""`POST /api/studio/refresh`: the credential, each answer and refusal, and the
route's limits, with apis as `live_refresh_support.RecordedApis` and the
replayer as a double. `test_live_refresh_integration.py` runs the real replayer.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import harness.pipeline.surface.parent as parent_surface_module
import httpx2
import pytest
from common.apis.auth import ApisAuthError, IdTokenProvider
from common.apis.client import LiveApisClient
from common.materialisation.frame_name import KIND_COLUMNS, frame_ref_for
from common.materialisation.frame_ref import FrameRef
from common.materialisation.records.mint_record import MintRecord
from common.service.call_limit import CallDeadline
from common.service.caller import VISITOR_TOKEN_HEADER
from common.service.lifecycle import LIFECYCLE
from data_mcp.definitions.holder import set_store as set_definition_store
from data_mcp.definitions.memory import InMemoryDefinitionStore
from data_mcp.definitions.protocol import StoredDefinition
from data_mcp.get_data.version_path import RootRead
from dfo_analysis_engine.identity.execution_identity import ExecutionIdentity
from dfo_analysis_engine.spec.recipe import replay_key, root_identity
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from fastmcp import FastMCP
from harness import server as server_module
from harness.agents.host.surface import child_executor
from harness.cards.rolling.recipe_replay import Pending, Refused, Replayed
from harness.pipeline.surface.parent import ParentSurface
from harness.pipeline.surface.tool_surface import ToolSurfaceUnavailableError
from harness.pipeline.surface.vouched import VouchedExecutor
from harness.server import create_app
from harness.settings import (
    LIVE_REFRESH_CALLER_TIMEOUT_S,
    LIVE_REFRESH_DEADLINE_MAX_S,
    Settings,
)
from harness.studio.auth import principal_for
from harness.studio.refresh import (
    HARD_STOP_GRACE_S,
    REFRESH_CODES,
    RUN_SPAN,
    RUN_TRACE_SPAN,
    LiveRefresh,
    _analysis_tools,
    build_live_refresh,
    create_live_refresh_router,
)
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from testkit.v2_contract import problem_response

from ..support.replay_support import (
    FIRST,
    OPTIONS,
    PRINCIPAL,
    RUNNER_EXECUTION_IDENTITY,
    SECOND,
    SPEC,
    Pair,
)
from ..support.studio.live_refresh_support import (
    CARD,
    DATASET_CARD,
    LIVE_PRINCIPAL,
    RECORDED_RENDER,
    RecordedApis,
    problem,
    refuse_mcp_http,
)

STUDIO_TOKEN = "studio-token-55d0"
OTHER_SPEC = "spec_" + "b" * 32
STORED: Pair = ("ops_" + "a" * 32, "ocv_" + "a" * 32)
REPLAYED: Pair = ("ops_" + "c" * 32, "ocv_" + "c" * 32)
# A frame an earlier replay stored under its replay key.
STORED_REPLAY: Pair = ("ops_" + "d" * 32, "ocv_" + "d" * 32)
NORMAL_FORM = "rnf_" + "1" * 32
SETTINGS = Settings(live_refresh_principal=LIVE_PRINCIPAL)
_STATUS = {row.code: row.status for row in REFRESH_CODES}
# The runner's execution identity, as `RecordedApis`' capabilities document names it.
RUNNER_IDENTITY = ExecutionIdentity(**RUNNER_EXECUTION_IDENTITY).canonical_string()


def recipe_of(frame: Pair, *datasets: str) -> dict[str, Any]:
    """A stored recipe of `frame` over `datasets` (default the one dataset), each
    recorded at its first version."""
    roots = [
        {
            "schema_version": 1,
            "frame": {"spec_id": spec_id, "content_version": FIRST},
            "dataset": {"spec_id": spec_id, "content_version": FIRST},
            "options": OPTIONS,
            "scope": {},
        }
        for spec_id in datasets or (SPEC,)
    ]
    return {
        "schema_version": 2,
        "normal_form_hash": NORMAL_FORM,
        "replay_key": f"rpk_of_{frame[0]}",
        "execution_identity": "engine|grammar|reduction",
        "tree": {"frame": {"spec_id": frame[0], "content_version": frame[1]}},
        "roots": roots,
        "anchor": None,
    }


class Replayer:
    """`replay_recipe`'s double: counts its entries and answers each from
    `outcomes`, the last one repeating. A `Replayed` stores its own recipe on `apis`
    under its frame, as the real replayer's publish does; one that carries none stores
    `recipe_of(REPLAYED)`, which has the stored recipe's normal form. `gate`, when set,
    holds every entry until it is released. `surfaces` keeps each entry's surface, and
    `minted` the root mints it was handed."""

    def __init__(self, apis: RecordedApis, *outcomes: Replayed | Pending | Refused | Exception):
        self.apis = apis
        self.outcomes = list(outcomes) or [
            Replayed(
                frame=FrameRef(spec_id=REPLAYED[0], content_version=REPLAYED[1]),
                recipe={},
            )
        ]
        self.entered = 0
        self.surfaces: list[str] = []
        self.minted: list[Sequence[RootRead | None]] = []
        self.gate: asyncio.Event | None = None

    async def __call__(
        self,
        recipe: Mapping[str, Any],
        *,
        surface: str,
        minted: Sequence[RootRead | None] = (),
        **_: Any,
    ) -> Replayed | Pending | Refused:
        self.entered += 1
        self.surfaces.append(surface)
        self.minted.append(minted)
        if self.gate is not None:
            await self.gate.wait()
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, Replayed):
            self.apis.recipes[(outcome.frame.spec_id, outcome.frame.content_version)] = (
                outcome.recipe or recipe_of(REPLAYED)
            )
        return outcome


@pytest.fixture
def apis() -> RecordedApis:
    """apis holding the card on a derived frame whose one dataset has moved."""
    fake = RecordedApis()
    fake.store_card(FrameRef(spec_id=STORED[0], content_version=STORED[1]))
    fake.recipes[STORED] = recipe_of(STORED)
    fake.heads[SPEC] = SECOND
    return fake


def service_over(fake: RecordedApis, replayer: Replayer, **overrides: Any) -> LiveRefresh:
    async def no_tool(**_: Any) -> Any:
        raise AssertionError("the replayer double calls no tool")

    options: dict[str, Any] = {
        "apis": fake.client(),
        "call_tool": no_tool,
        "deadline_s": 30.0,
        "requests_per_s": 100.0,
        "burst": 100,
        "max_in_flight": 100,
        "replay": replayer,
    }
    return LiveRefresh(**(options | overrides))


def client_of(service: LiveRefresh, *, settings: Settings = SETTINGS) -> httpx2.AsyncClient:
    app = FastAPI()
    app.state.live_refresh = service
    app.include_router(create_live_refresh_router(settings=settings))
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://harness")


async def refresh(
    client: httpx2.AsyncClient,
    *,
    component_id: str = CARD,
    token: str | None = LIVE_PRINCIPAL,
    body: Any = None,
) -> httpx2.Response:
    return await client.post(
        "/api/studio/refresh",
        json=body if body is not None else {"component_id": component_id, "revision": 1},
        headers={"Authorization": f"Bearer {token}"} if token is not None else {},
    )


def assert_refused(response: httpx2.Response, code: str) -> None:
    """`response` is the refusal `code` under the status `REFRESH_CODES` lists for
    it, or 422 for a code passed through from another service."""
    assert (response.status_code, response.json()["code"]) == (_STATUS.get(code, 422), code)
    assert isinstance(response.json()["detail"], str)


# --- the credential -------------------------------------------------------------


@pytest.mark.parametrize(
    "authorization",
    [
        None,
        "",
        "Bearer ",
        "Bearer wrong",
        f"Bearer {STUDIO_TOKEN}",
        f"Bearer {PRINCIPAL}",
        f"Basic {LIVE_PRINCIPAL}",
        LIVE_PRINCIPAL,
        f"Bearer {LIVE_PRINCIPAL}x",
        "Bearer principál",
    ],
)
async def test_any_other_credential_is_refused_before_dfo_apis_is_asked(
    apis: RecordedApis, authorization: str | None
) -> None:
    replayer = Replayer(apis)
    settings = Settings(live_refresh_principal=LIVE_PRINCIPAL, studio_api_token=STUDIO_TOKEN)
    async with client_of(service_over(apis, replayer), settings=settings) as client:
        response = await client.post(
            "/api/studio/refresh",
            json={"component_id": CARD, "revision": 1},
            headers={"Authorization": authorization.encode()} if authorization is not None else {},
        )

    assert_refused(response, "unauthorized")
    assert response.headers["www-authenticate"] == "Bearer"
    assert (apis.requests, replayer.entered) == ([], 0)


@pytest.mark.parametrize("unset", [None, "", "   "])
@pytest.mark.parametrize("token", ["", "anything", "None"])
async def test_an_unset_principal_refuses_every_caller(
    apis: RecordedApis, unset: str | None, token: str
) -> None:
    settings = Settings(live_refresh_principal=unset)
    async with client_of(service_over(apis, Replayer(apis)), settings=settings) as client:
        response = await refresh(client, token=token)

    assert_refused(response, "unauthorized")
    assert apis.requests == []


def test_a_server_without_the_principal_says_at_startup_that_the_route_is_closed(
    monkeypatch: pytest.MonkeyPatch,
    pg_database_url: str,
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        server_module.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )

    create_app(settings=Settings(database_url=pg_database_url, studio_api_token=STUDIO_TOKEN))
    closed = [w for w in warnings if "LIVE REFRESH IS CLOSED" in w]
    create_app(
        settings=Settings(
            database_url=pg_database_url,
            studio_api_token=STUDIO_TOKEN,
            live_refresh_principal="set",
        )
    )

    assert len(closed) == 1
    assert len([w for w in warnings if "LIVE REFRESH IS CLOSED" in w]) == 1


def test_the_studio_token_does_not_open_the_served_route(pg_database_url: str) -> None:
    app = create_app(
        settings=Settings(
            database_url=pg_database_url,
            studio_api_token=STUDIO_TOKEN,
            live_refresh_principal=LIVE_PRINCIPAL,
        )
    )
    response = TestClient(app).post(
        "/api/studio/refresh",
        json={"component_id": CARD, "revision": 1},
        headers={"Authorization": f"Bearer {STUDIO_TOKEN}"},
    )

    assert (response.status_code, response.json()["code"]) == (401, "unauthorized")


@pytest.mark.parametrize("studio_api_token", [None, STUDIO_TOKEN])
def test_the_live_principal_opens_no_other_studio_route(
    studio_api_token: str | None, pg_database_url: str
) -> None:
    settings = Settings(
        database_url=pg_database_url,
        studio_api_token=studio_api_token,
        live_refresh_principal=LIVE_PRINCIPAL,
    )

    with pytest.raises(HTTPException) as refused:
        principal_for(f"Bearer {LIVE_PRINCIPAL}", settings=settings)
    assert refused.value.status_code == 401

    response = TestClient(create_app(settings=settings)).post(
        "/api/studio/turn",
        json={
            "kind": "turn.request",
            "schema_version": 1,
            "conversation_id": "c_live_refresh",
            "message": "kenya oda 2023",
        },
        headers={"Authorization": f"Bearer {LIVE_PRINCIPAL}"},
    )
    assert response.status_code == 401


def test_one_value_for_both_studio_credentials_fails_at_startup() -> None:
    with pytest.raises(ValueError, match="LIVE_REFRESH_PRINCIPAL"):
        Settings(studio_api_token="same", live_refresh_principal="same")


def test_a_deadline_too_short_to_mint_a_root_fails_at_startup() -> None:
    with pytest.raises(ValueError, match="live_refresh_deadline_s"):
        Settings(live_refresh_deadline_s=29.0)


def test_a_deadline_whose_hard_stop_outlasts_the_websites_call_fails_at_startup() -> None:
    longest = Settings(live_refresh_deadline_s=LIVE_REFRESH_DEADLINE_MAX_S)

    assert longest.live_refresh_deadline_s + HARD_STOP_GRACE_S == LIVE_REFRESH_CALLER_TIMEOUT_S
    with pytest.raises(ValueError, match="live_refresh_deadline_s"):
        Settings(live_refresh_deadline_s=LIVE_REFRESH_DEADLINE_MAX_S + 0.5)


async def test_neither_principal_reaches_a_log_line(
    apis: RecordedApis, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    async with client_of(service_over(apis, Replayer(apis))) as client:
        assert (await refresh(client)).json()["status"] == "redrawn"
        apis.render_answer = problem("render.render_target_mismatch", status=403, code="x")
        await refresh(client)
        await refresh(client, token="wrong")

    assert "studio refresh: component=" in caplog.text
    assert LIVE_PRINCIPAL not in caplog.text
    assert PRINCIPAL not in caplog.text


# --- the request and the card ---------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {},
        [],
        {"component_id": CARD},
        {"component_id": CARD, "revision": 0},
        {"component_id": CARD, "revision": "1"},
        {"component_id": CARD, "revision": True},
        {"component_id": "../recipes", "revision": 1},
        {"component_id": CARD, "revision": 1, "frame": {}},
    ],
)
async def test_a_malformed_body_is_refused(apis: RecordedApis, body: Any) -> None:
    async with client_of(service_over(apis, Replayer(apis))) as client:
        response = await client.post(
            "/api/studio/refresh", json=body, headers={"Authorization": f"Bearer {LIVE_PRINCIPAL}"}
        )

    assert_refused(response, "request_invalid")
    assert apis.requests == []


def unknown_card(apis: RecordedApis) -> str:
    return "cmp_unknown"


def dataset_card(apis: RecordedApis) -> str:
    return DATASET_CARD


def card_on_no_known_frame(apis: RecordedApis) -> str:
    apis.cards[CARD] = ("note_1", "v1")
    return CARD


def card_without_a_recipe(apis: RecordedApis) -> str:
    del apis.recipes[STORED]
    return CARD


def card_whose_recipe_has_no_mint_record(apis: RecordedApis) -> str:
    apis.recipes[STORED]["roots"] = [{"spec_id": SPEC}]
    return CARD


def card_whose_unmigrated_recipe_has_no_mint_record(apis: RecordedApis) -> str:
    """A row dfo-apis' recipe migration has not reached, whose root names no dataset:
    the migration, and not the root's shape, is what it waits on."""
    apis.recipes[STORED] |= {"schema_version": 1, "roots": [{"spec_id": SPEC}]}
    return CARD


def card_whose_recipe_has_no_normal_form(apis: RecordedApis) -> str:
    del apis.recipes[STORED]["normal_form_hash"]
    return CARD


@pytest.mark.parametrize(
    ("arrange", "code"),
    [
        (unknown_card, "component_not_found"),
        (dataset_card, "dataset_frame"),
        (card_on_no_known_frame, "frame_unsupported"),
        (card_without_a_recipe, "recipe_missing"),
        (card_whose_recipe_has_no_mint_record, "recipe_invalid"),
        (card_whose_recipe_has_no_normal_form, "recipe_invalid"),
        (card_whose_unmigrated_recipe_has_no_mint_record, "recipe_not_migrated"),
    ],
)
async def test_a_card_that_cannot_be_replayed_is_refused_before_any_root_is_asked_about(
    apis: RecordedApis, arrange: Any, code: str
) -> None:
    replayer = Replayer(apis)
    component_id = arrange(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client, component_id=component_id)

    assert_refused(response, code)
    assert response.headers["cache-control"] == "no-store"
    assert apis.calls("/frames/refresh") == []
    assert replayer.entered == 0


# --- the roots ------------------------------------------------------------------


async def test_a_card_whose_roots_carry_a_member_this_build_does_not_know_is_checked(
    apis: RecordedApis,
) -> None:
    """A recipe published by a build whose mint record carries a later member is read
    as `read_mint_record` reads a stored record."""
    recipe = recipe_of(STORED)
    recipe["roots"] = [{**root, "a_later_member": "x"} for root in recipe["roots"]]
    apis.recipes[STORED] = recipe
    apis.heads = {SPEC: FIRST}
    async with client_of(service_over(apis, Replayer(apis))) as client:
        response = await refresh(client)

    assert (response.status_code, response.json()) == (200, {"status": "current"})


@pytest.mark.parametrize(
    ("version", "frozen", "code"),
    [
        (1, False, "recipe_not_migrated"),
        (None, False, "recipe_not_migrated"),
        (1, True, "recipe_frozen"),
        (2, False, None),
        (2, True, None),
        (3, False, "recipe_invalid"),
    ],
    ids=["unmigrated", "unversioned", "frozen", "canonical", "canonical-marked", "unknown"],
)
@pytest.mark.parametrize("held", [False, True], ids=["roots-stand", "replay-held"])
async def test_a_card_refreshes_only_on_a_recipe_in_the_canonical_form(
    apis: RecordedApis, version: int | None, frozen: bool, code: str | None, held: bool
) -> None:
    """dfo-apis writes `schema_version` 2 on a recipe its write path or its migration
    sweep made canonical. A row below it, versioned 1 or not at all, may hold a root
    whose request does not say the party kinds it reads, such as a flow root
    recorded with `columns: []`, so it refuses `recipe_not_migrated`, which a retry
    clears once the migration has run, even while its pair stands or apis holds its
    replay. A version 1 row whose owner accepted it as one the migration cannot
    settle (the `frozen` member) refuses `recipe_frozen`, which no retry clears.
    Any other version is no recipe this build reads."""
    recipe = apis.recipes[STORED]
    del recipe["schema_version"]
    if version is not None:
        recipe["schema_version"] = version
    if frozen:
        recipe["frozen"] = "root_not_read"
    if held:
        apis.versions[SPEC] = listed((SECOND, None), (FIRST, None))
        key = replay_key(
            normal_form_hash=NORMAL_FORM,
            root_datasets=[{"spec_id": SPEC, "content_version": SECOND}],
            execution_identities=[RUNNER_IDENTITY],
        )
        apis.recipes[REPLAYED] = recipe_of(REPLAYED) | {"replay_key": key}
    else:
        apis.heads = {SPEC: FIRST}
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert replayer.entered == 0
    if code is not None:
        assert_refused(response, code)
        assert apis.calls("/frames/refresh") == []
    elif held:
        assert response.json() == {"status": "redrawn", "render": RECORDED_RENDER}
    else:
        assert (response.status_code, response.json()) == (200, {"status": "current"})


async def test_a_card_with_a_root_marked_shared_keeps_drawing_the_replay_apis_holds(
    apis: RecordedApis,
) -> None:
    """A root dfo-apis' recipe migration marked `rendering_shared` true never replays
    (`recipe_replay`), and its card keeps drawing the replay apis holds."""
    (root,) = apis.recipes[STORED]["roots"]
    root["rendering_shared"] = True
    apis.versions[SPEC] = listed((SECOND, None), (FIRST, None))
    key = replay_key(
        normal_form_hash=NORMAL_FORM,
        root_datasets=[{"spec_id": SPEC, "content_version": SECOND}],
        execution_identities=[RUNNER_IDENTITY],
    )
    apis.recipes[REPLAYED] = recipe_of(REPLAYED) | {"replay_key": key}
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert response.json() == {"status": "redrawn", "render": RECORDED_RENDER}
    assert apis.rendered_on() == [REPLAYED]
    assert replayer.entered == 0


async def test_a_card_whose_roots_are_all_current_stands_and_nothing_else_is_asked(
    apis: RecordedApis, flow_definition: SuspendingDefinitionStore
) -> None:
    apis.recipes[STORED] = recipe_of(STORED, SPEC, OTHER_SPEC)
    apis.heads = {SPEC: FIRST, OTHER_SPEC: FIRST}
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert (response.status_code, response.json()) == (200, {"status": "current"})
    assert len(apis.calls("/frames/refresh")) == 2
    assert flow_definition.reads == []
    assert apis.calls("/versions") == []
    assert apis.calls("/recipes/replays/") == []
    assert apis.calls("/render") == []
    assert replayer.entered == 0


async def test_a_rebuilding_root_answers_pending_with_the_longest_wait(apis: RecordedApis) -> None:
    third = "spec_" + "d" * 32
    recipe = recipe_of(STORED, SPEC, OTHER_SPEC, third)
    recipe["roots"][0] |= {
        "options": {**OPTIONS, "columns": list(KIND_COLUMNS)},
        "enrichment_stamp": "stamp-old",
    }
    apis.recipes[STORED] = recipe
    apis.heads = {SPEC: SECOND}
    apis.rebuilding = {OTHER_SPEC: 1.5, third: 4.0}
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert (response.status_code, response.json()) == (
        200,
        {"status": "pending", "retry_after_s": 4.0},
    )
    assert apis.calls("/versions") == []
    assert apis.calls("/recipes/replays/") == []
    assert replayer.entered == 0


async def test_a_frame_already_replayed_from_these_root_versions_is_rendered_without_a_replay(
    apis: RecordedApis, flow_definition: SuspendingDefinitionStore
) -> None:
    # The root records neither columns nor a stamp, so its replay mints it as recorded,
    # without kinds, and its pair names it.
    apis.versions[SPEC] = listed((SECOND, None), (FIRST, None))
    key = replay_key(
        normal_form_hash=NORMAL_FORM,
        root_datasets=[{"spec_id": SPEC, "content_version": SECOND}],
        execution_identities=[RUNNER_IDENTITY],
    )
    apis.recipes[REPLAYED] = recipe_of(REPLAYED) | {"replay_key": key}
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert response.json() == {"status": "redrawn", "render": RECORDED_RENDER}
    assert [request.url.path for request in apis.calls("/recipes/replays/")] == [
        f"/api/datasets/recipes/replays/{key}"
    ]
    assert apis.rendered_on() == [REPLAYED]
    assert replayer.entered == 0
    assert flow_definition.reads == []


async def test_without_an_execution_identity_from_dfo_apis_no_replay_is_looked_up(
    apis: RecordedApis,
) -> None:
    """An apis whose capabilities name no runner identity: no replay key can be
    known, so a frame stored under one is not looked up and the card replays."""
    apis.execution_identity = None
    apis.versions[SPEC] = listed((SECOND, None), (FIRST, None))
    key = replay_key(
        normal_form_hash=NORMAL_FORM,
        root_datasets=[{"spec_id": SPEC, "content_version": SECOND}],
        execution_identities=[RUNNER_IDENTITY],
    )
    apis.recipes[STORED_REPLAY] = recipe_of(STORED_REPLAY) | {"replay_key": key}
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert response.json() == {"status": "redrawn", "render": RECORDED_RENDER}
    assert apis.calls("/recipes/replays/") == []
    assert apis.rendered_on() == [REPLAYED]
    assert replayer.entered == 1


@pytest.mark.parametrize(
    ("versions_answer", "outcome"),
    [
        (None, "current"),
        (
            httpx2.Response(
                503,
                json={"code": "internal_error", "retryable": False},
                headers={"content-type": "application/problem+json"},
            ),
            None,
        ),
    ],
    ids=["listed", "versions-unavailable"],
)
async def test_kind_roots_on_one_dataset_read_its_versions_once(
    apis: RecordedApis, versions_answer: httpx2.Response | None, outcome: str | None
) -> None:
    """Two stamped roots on one dataset whose pairs stand. The listed stamp says
    whether their kinds still stand, so a refresh that cannot read it is refused."""
    recipe = recipe_of(STORED, SPEC, SPEC)
    for root in recipe["roots"]:
        root.update(
            options={**OPTIONS, "columns": list(KIND_COLUMNS)}, enrichment_stamp="stamp-old"
        )
    apis.recipes[STORED] = recipe
    apis.heads[SPEC] = FIRST
    apis.versions[SPEC] = listed((FIRST, "stamp-old"))
    apis.versions_answer = versions_answer
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    if outcome is None:
        assert_refused(response, "upstream_unavailable")
    else:
        assert response.json() == {"status": outcome}
    assert len(apis.calls("/versions")) == 1
    assert replayer.entered == 0


@pytest.mark.parametrize(
    ("listed_stamp", "status", "replayed"),
    [("stamp-old", "current", False), ("stamp-new", "redrawn", True)],
    ids=["same-stamp", "stamp-moved"],
)
async def test_a_kind_root_on_a_standing_version_is_current_only_under_its_own_stamp(
    apis: RecordedApis, listed_stamp: str, status: str, replayed: bool
) -> None:
    kinds = {**OPTIONS, "columns": list(KIND_COLUMNS)}
    recipe = recipe_of(STORED)
    recipe["roots"][0] |= {
        "frame": frame_ref_for(
            spec_id=SPEC, content_version=FIRST, columns=KIND_COLUMNS, enrichment_stamp="stamp-old"
        ).model_dump(),
        "options": kinds,
        "enrichment_stamp": "stamp-old",
    }
    apis.recipes[STORED] = recipe
    apis.heads[SPEC] = FIRST
    apis.versions[SPEC] = listed((FIRST, listed_stamp))
    apis.enrichment_stamp = listed_stamp
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    key = replay_key(
        normal_form_hash=NORMAL_FORM,
        root_datasets=[
            root_identity(
                {"spec_id": SPEC, "content_version": FIRST}, enrichment_stamp=listed_stamp
            )
        ],
        execution_identities=[RUNNER_IDENTITY],
    )
    looked_up = [f"/api/datasets/recipes/replays/{key}"] if replayed else []

    assert response.json()["status"] == status
    assert replayer.entered == int(replayed)
    assert [request.url.path for request in apis.calls("/recipes/replays/")] == looked_up


def kind_recipe(
    frame: Pair, *, content_version: str, stamp: str | None, keyed: bool = False
) -> dict[str, Any]:
    """A recipe of `frame` whose root records the kind columns and `stamp`, the stamp of
    the kind file its mint read. `keyed` gives it the replay key the runner stores a
    replay under (`dfo_analysis_engine.spec.recipe.replay_key`), for a recipe a replay gives."""
    recipe = recipe_of(frame)
    recipe["roots"][0] |= {
        "frame": frame_ref_for(
            spec_id=SPEC,
            content_version=content_version,
            columns=KIND_COLUMNS,
            enrichment_stamp=stamp,
        ).model_dump(),
        "dataset": {"spec_id": SPEC, "content_version": content_version},
        "options": {**OPTIONS, "columns": list(KIND_COLUMNS)},
        **({} if stamp is None else {"enrichment_stamp": stamp}),
    }
    if keyed:
        recipe["replay_key"] = replay_key(
            normal_form_hash=NORMAL_FORM,
            root_datasets=[
                root_identity(
                    {"spec_id": SPEC, "content_version": content_version}, enrichment_stamp=stamp
                )
            ],
            execution_identities=[RUNNER_IDENTITY],
        )
    return recipe


def replaying(apis: RecordedApis, recipe: dict[str, Any]) -> Replayer:
    """A replayer whose replay publishes `recipe` on `REPLAYED`."""
    return Replayer(
        apis,
        Replayed(
            frame=FrameRef(spec_id=REPLAYED[0], content_version=REPLAYED[1]),
            recipe=recipe,
        ),
    )


def listed(*versions: tuple[str, str | None]) -> list[dict[str, Any]]:
    """Versions answer entries, newest first, each with the stamp a kind file of it
    carries, or none for a frame with no party role."""
    return [
        {"content_version": version, "rendering": "plain"}
        | ({} if stamp is None else {"enrichment_stamp": stamp})
        for version, stamp in versions
    ]


async def test_a_kind_root_of_a_frame_with_no_party_role_is_replayed_once_per_dataset_move(
    apis: RecordedApis,
) -> None:
    # apis serves the root's kind file unstamped, and its versions answer lists the
    # code index's stamp at the top and none on any version.
    apis.recipes[STORED] = kind_recipe(STORED, content_version=FIRST, stamp=None)
    apis.heads[SPEC] = FIRST
    apis.versions[SPEC] = listed((SECOND, None), (FIRST, None))
    apis.enrichment_stamp = "stamp-new"
    replayer = replaying(
        apis, kind_recipe(REPLAYED, content_version=SECOND, stamp=None, keyed=True)
    )
    async with client_of(service_over(apis, replayer)) as client:
        standing = await refresh(client)
        apis.heads[SPEC] = SECOND
        after_move = [(await refresh(client)).json()["status"] for _ in range(3)]

    assert standing.json() == {"status": "current"}
    assert after_move == 3 * ["redrawn"]
    assert replayer.entered == 1


async def test_a_stamped_root_whose_dataset_moves_is_replayed_once(apis: RecordedApis) -> None:
    apis.recipes[STORED] = kind_recipe(STORED, content_version=FIRST, stamp="stamp-new")
    apis.heads[SPEC] = SECOND
    apis.versions[SPEC] = listed((SECOND, "stamp-new"), (FIRST, "stamp-new"))
    apis.enrichment_stamp = "stamp-new"
    published = kind_recipe(REPLAYED, content_version=SECOND, stamp="stamp-new", keyed=True)
    replayer = replaying(apis, published)
    async with client_of(service_over(apis, replayer)) as client:
        statuses = [(await refresh(client)).json()["status"] for _ in range(3)]

    assert statuses == 3 * ["redrawn"]
    assert replayer.entered == 1
    assert [request.url.path for request in apis.calls("/recipes/replays/")] == 3 * [
        f"/api/datasets/recipes/replays/{published['replay_key']}"
    ]
    assert apis.rendered_on() == 3 * [REPLAYED]


async def test_a_stamped_root_whose_kinds_change_on_a_standing_version_is_replayed_once(
    apis: RecordedApis,
) -> None:
    apis.recipes[STORED] = kind_recipe(STORED, content_version=FIRST, stamp="stamp-old")
    apis.heads[SPEC] = FIRST
    apis.versions[SPEC] = listed((FIRST, "stamp-new"))
    apis.enrichment_stamp = "stamp-new"
    replayer = replaying(
        apis, kind_recipe(REPLAYED, content_version=FIRST, stamp="stamp-new", keyed=True)
    )
    async with client_of(service_over(apis, replayer)) as client:
        statuses = [(await refresh(client)).json()["status"] for _ in range(3)]

    assert statuses == 3 * ["redrawn"]
    assert replayer.entered == 1


async def test_an_unstamped_kind_root_whose_version_now_holds_a_party_role_is_replayed_once(
    apis: RecordedApis,
) -> None:
    # Recorded from an unstamped file, as a mint under an apis that sent no stamps
    # names one, while the version's frame holds a party role whose kinds carry a stamp.
    apis.recipes[STORED] = kind_recipe(STORED, content_version=FIRST, stamp=None)
    apis.heads[SPEC] = FIRST
    apis.versions[SPEC] = listed((FIRST, "stamp-new"))
    apis.enrichment_stamp = "stamp-new"
    replayer = replaying(
        apis, kind_recipe(REPLAYED, content_version=FIRST, stamp="stamp-new", keyed=True)
    )
    async with client_of(service_over(apis, replayer)) as client:
        statuses = [(await refresh(client)).json()["status"] for _ in range(3)]
        apis.store_card(FrameRef(spec_id=REPLAYED[0], content_version=REPLAYED[1]))
        on_replayed = await refresh(client)

    assert statuses == 3 * ["redrawn"]
    assert on_replayed.json() == {"status": "current"}
    assert replayer.entered == 1


async def test_a_stamped_root_whose_version_lists_no_stamp_is_replayed_once_and_logged(
    apis: RecordedApis, caplog: pytest.LogCaptureFixture
) -> None:
    """The version's frame holds no party role, so its mint serves an unstamped kind
    file, and the refresh names the root unstamped too."""
    apis.recipes[STORED] = kind_recipe(STORED, content_version=FIRST, stamp="stamp-old")
    apis.heads[SPEC] = FIRST
    apis.versions[SPEC] = listed((FIRST, None))
    apis.enrichment_stamp = "stamp-new"
    replayer = replaying(apis, kind_recipe(REPLAYED, content_version=FIRST, stamp=None, keyed=True))
    with caplog.at_level(logging.WARNING, logger="harness.studio.refresh"):
        async with client_of(service_over(apis, replayer)) as client:
            statuses = [(await refresh(client)).json()["status"] for _ in range(3)]

    assert statuses == 3 * ["redrawn"]
    assert replayer.entered == 1
    assert any("lists no enrichment_stamp" in record.message for record in caplog.records)


class SuspendingDefinitionStore(InMemoryDefinitionStore):
    """A definition store whose read suspends, as `GcsDefinitionStore.get` does in
    `asyncio.to_thread`. `reads` lists the `spec_id` of every read."""

    def __init__(self) -> None:
        super().__init__()
        self.reads: list[str] = []

    async def get(self, spec_id: str, *, schema_version: int) -> StoredDefinition | None:
        self.reads.append(spec_id)
        await asyncio.sleep(0)
        return await super().get(spec_id, schema_version=schema_version)


@pytest.fixture
def flow_definition() -> Iterator[SuspendingDefinitionStore]:
    """The definition store holding `SPEC` as a flow dataset. A replay mints a root
    with its recorded options whatever its definition says, so a refresh reads none."""
    held = SuspendingDefinitionStore()
    identity = {"entities": {"origin": ["country/FRA"]}}
    asyncio.run(
        held.put_many(
            [
                StoredDefinition(
                    spec_id=SPEC, schema_version=1, canonical_bytes=json.dumps(identity).encode()
                )
            ]
        )
    )
    set_definition_store(held)
    yield held
    set_definition_store(None)


def replayed_under(stamp: str, *, content_version: str = FIRST) -> dict[str, Any]:
    """The recipe a replay of `recipe_of(STORED)` gives when its flow root mints
    `content_version` with party kinds under `stamp`: the root states its recorded
    options and the stamp its mint record holds, and the key names the stamp
    (`dfo_analysis_engine.spec.recipe.replay_key`)."""
    root = MintRecord(
        frame=frame_ref_for(
            spec_id=SPEC,
            content_version=content_version,
            columns=KIND_COLUMNS,
            enrichment_stamp=stamp,
        ),
        dataset=FrameRef(spec_id=SPEC, content_version=content_version),
        options=OPTIONS,
        enrichment_stamp=stamp,
    )
    key = replay_key(
        normal_form_hash=NORMAL_FORM,
        root_datasets=[
            root_identity(
                {"spec_id": SPEC, "content_version": content_version}, enrichment_stamp=stamp
            )
        ],
        execution_identities=[RUNNER_IDENTITY],
    )
    return recipe_of(REPLAYED) | {"replay_key": key, "roots": [root.model_dump(mode="json")]}


async def test_a_flow_root_recorded_without_kinds_is_looked_up_under_its_pair_alone(
    apis: RecordedApis, flow_definition: SuspendingDefinitionStore
) -> None:
    """A replay mints a root with its recorded options, so a flow root recorded with
    neither columns nor a stamp mints no kinds and is named by its pair alone, though
    its current version lists a stamp. Its definition is never read."""
    apis.heads[SPEC] = FIRST
    apis.versions[SPEC] = listed((SECOND, "stamp-new"), (FIRST, "stamp-new"))
    apis.enrichment_stamp = "stamp-new"
    key = replay_key(
        normal_form_hash=NORMAL_FORM,
        root_datasets=[{"spec_id": SPEC, "content_version": SECOND}],
        execution_identities=[RUNNER_IDENTITY],
    )
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        standing = await refresh(client)
        apis.heads[SPEC] = SECOND
        moved = await refresh(client)

    assert standing.json() == {"status": "current"}
    assert moved.json()["status"] == "redrawn"
    assert [request.url.path for request in apis.calls("/recipes/replays/")] == [
        f"/api/datasets/recipes/replays/{key}"
    ]
    assert replayer.entered == 1
    assert flow_definition.reads == []


async def test_a_replay_published_under_another_key_is_logged(
    apis: RecordedApis, caplog: pytest.LogCaptureFixture
) -> None:
    published = replayed_under("stamp-other")
    replayer = Replayer(
        apis,
        Replayed(
            frame=FrameRef(spec_id=REPLAYED[0], content_version=REPLAYED[1]),
            recipe=published,
        ),
    )
    with caplog.at_level(logging.WARNING, logger="harness.studio.refresh"):
        async with client_of(service_over(apis, replayer)) as client:
            response = await refresh(client)

    assert response.json()["status"] == "redrawn"
    [logged] = [record for record in caplog.records if record.name == "harness.studio.refresh"]
    assert published["replay_key"] in logged.args


# --- the replay and the render --------------------------------------------------


async def test_a_replayed_card_is_rendered_on_the_new_frame(apis: RecordedApis) -> None:
    """The website shows the share, so the replay serves the website surface."""
    replayer = Replayer(apis)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert (response.status_code, response.json()) == (
        200,
        {"status": "redrawn", "render": RECORDED_RENDER},
    )
    assert apis.rendered_on() == [REPLAYED]
    assert replayer.surfaces == ["website"]


async def test_a_refresh_runs_under_one_span_of_its_own_beside_the_request_that_started_it(
    apis: RecordedApis, exported_spans: InMemorySpanExporter
) -> None:
    """Every request for the card joins its run, so the run records on none of their
    traces. It opens a span of its own, the root of its trace, which names the card and
    the trace of the request that started it, and its replay's calls nest under it."""
    seen: list[trace.SpanContext] = []

    class Traced(Replayer):
        async def __call__(self, *args: Any, **kwargs: Any) -> Any:
            seen.append(trace.get_current_span().get_span_context())
            return await super().__call__(*args, **kwargs)

    service = service_over(apis, Traced(apis))
    with trace.get_tracer(__name__).start_as_current_span("request") as request:
        answer = await service.answer(component_id=CARD, revision=1)

    assert answer.outcome == "redrawn"
    (run,) = [span for span in exported_spans.get_finished_spans() if span.name == RUN_SPAN]
    assert run.parent is None
    assert run.context.trace_id != request.get_span_context().trace_id
    assert dict(run.attributes or {}) == {
        "dfo.component_id": CARD,
        "dfo.revision": 1,
        "dfo.started_by_trace_id": format(request.get_span_context().trace_id, "032x"),
    }
    assert [(seen_in.trace_id, seen_in.span_id) for seen_in in seen] == [
        (run.context.trace_id, run.context.span_id)
    ]


async def test_each_request_that_waits_on_a_run_names_its_trace(
    apis: RecordedApis, exported_spans: InMemorySpanExporter
) -> None:
    """The request that started a run and one that joined it each record the run's
    trace on their own, so an operator reading either finds the run."""
    replayer = Replayer(apis)
    replayer.gate = asyncio.Event()
    service = service_over(apis, replayer)
    tracer = trace.get_tracer(__name__)

    async def request(name: str) -> trace.SpanContext:
        with tracer.start_as_current_span(name) as span:
            await service.answer(component_id=CARD, revision=1)
        return span.get_span_context()

    started = asyncio.create_task(request("started"))
    while replayer.entered == 0:
        await asyncio.sleep(0)
    joined = asyncio.create_task(request("joined"))
    await asyncio.sleep(0)
    replayer.gate.set()
    requests = await asyncio.gather(started, joined)

    spans = exported_spans.get_finished_spans()
    (run,) = [span for span in spans if span.name == RUN_SPAN]
    named = {
        span.parent.span_id: (span.attributes or {}).get("dfo.run_trace_id")
        for span in spans
        if span.name == RUN_TRACE_SPAN and span.parent is not None
    }
    assert replayer.entered == 1
    assert named == {request.span_id: format(run.context.trace_id, "032x") for request in requests}


@pytest.mark.parametrize("reason", ["mint_queued", "deadline", "busy"])
async def test_a_replay_that_has_not_finished_answers_pending_with_its_wait(
    apis: RecordedApis, reason: Any
) -> None:
    replayer = Replayer(apis, Pending(retry_after_s=2.5, reason=reason))
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert (response.status_code, response.json()) == (
        200,
        {"status": "pending", "retry_after_s": 2.5},
    )
    assert apis.calls("/render") == []


async def test_a_replay_refusal_is_answered_under_its_own_code(apis: RecordedApis) -> None:
    replayer = Replayer(
        apis, Refused(code="growth_gap_year", detail="2021 is missing", stage="verb")
    )
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert_refused(response, "growth_gap_year")
    assert response.json()["detail"] == "2021 is missing"
    assert apis.calls("/render") == []


@pytest.mark.parametrize(
    ("outcomes", "expected"),
    [
        (1, "redrawn"),
        (2, "pending"),
    ],
)
async def test_a_dataset_that_moves_under_a_replay_is_replayed_once_more_then_waits(
    apis: RecordedApis, outcomes: int, expected: str
) -> None:
    moved = Refused(code="upstream_version_changed", detail="moved", stage="mint")
    done = Replayed(
        frame=FrameRef(spec_id=REPLAYED[0], content_version=REPLAYED[1]),
        recipe={},
    )
    replayer = Replayer(apis, *[moved] * outcomes, done)
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert (response.status_code, response.json()["status"]) == (200, expected)
    assert replayer.entered == 2


async def test_root_mints_a_caller_hands_in_stand_for_the_first_replays_alone(
    apis: RecordedApis,
) -> None:
    """A dataset that moved under the first replay moved under the caller's mints
    too, so the second replay mints every root itself."""
    moved = Refused(code="upstream_version_changed", detail="moved", stage="mint")
    replayer = Replayer(apis, moved, Pending(retry_after_s=1.0, reason="busy"))
    root = FrameRef(spec_id=SPEC, content_version=FIRST)
    minted = [RootRead(frame=root, dataset=root)]

    await service_over(apis, replayer).replay(
        {}, deadline=CallDeadline.after(30.0), surface="studio", minted=minted
    )

    assert replayer.minted == [minted, ()]


@pytest.mark.parametrize(
    ("answer", "code"),
    [
        (problem("render.render_target_mismatch", status=409, code="render_target_mismatch"), None),
        (problem("render.render_target_mismatch", status=422, code="binding_invalid"), None),
        (problem("render.render_target_mismatch", status=403, code="refresh_not_permitted"), None),
        (httpx2.Response(418, json={"retryable": False}), "dfo_apis_refused"),
        (
            problem(
                "render.render_target_mismatch",
                status=409,
                code="frame_unavailable",
                retryable=True,
            ),
            "upstream_unavailable",
        ),
        (
            problem("render.render_target_mismatch", status=500, code="internal_error"),
            "upstream_unavailable",
        ),
        (httpx2.Response(502, text="bad gateway"), "upstream_unavailable"),
        (httpx2.ConnectError("refused"), "upstream_unavailable"),
        # An answer arrived and cannot be read: no retry mends it.
        (httpx2.DecodingError("bad gzip"), "response_invalid"),
        (httpx2.TooManyRedirects("loop"), "response_invalid"),
    ],
)
async def test_a_render_refusal_keeps_dfo_apis_code_and_a_failure_is_upstream_unavailable(
    apis: RecordedApis, answer: httpx2.Response | Exception, code: str | None
) -> None:
    apis.render_answer = answer
    async with client_of(service_over(apis, Replayer(apis))) as client:
        response = await refresh(client)

    if code is None:
        assert isinstance(answer, httpx2.Response)
        code = answer.json()["code"]
    assert_refused(response, code)


@pytest.mark.parametrize(
    ("retryable", "code"),
    [(True, "upstream_unavailable"), (False, "refresh_not_configured")],
    ids=["retryable", "final"],
)
async def test_a_tool_call_that_does_not_complete_is_refused_as_a_retry_would_find_it(
    apis: RecordedApis, retryable: bool, code: str
) -> None:
    """A tool call a retry can complete is `upstream_unavailable`; one a retry meets
    again, such as an op no server lists, is `refresh_not_configured`."""
    replayer = Replayer(
        apis, ToolSurfaceUnavailableError("analysis-mcp did not answer", retryable=retryable)
    )
    async with client_of(service_over(apis, replayer)) as client:
        response = await refresh(client)

    assert_refused(response, code)


async def test_a_routing_listing_that_cannot_be_read_is_answered_with_a_refresh_code(
    apis: RecordedApis, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fault reading the analysis servers' listing to route a replay's call, outside
    a server's own read, answers a code of the route's own."""
    analysis = FastMCP(name="analysis-mcp")

    @analysis.tool(name="aggregate")
    def aggregate() -> str:
        return "summed"

    def unreadable(server: str, tool: object) -> Any:
        raise ValueError("a schema the surface cannot read")

    monkeypatch.setattr(parent_surface_module, "tool_schema", unreadable)

    async def replay(recipe: Mapping[str, Any], *, call_tool: Any, **_: Any) -> Any:
        await call_tool(name="aggregate", arguments={})
        raise AssertionError("the call above raises")

    surface = ParentSurface(servers=(analysis,), executor=child_executor)
    service = service_over(apis, Replayer(apis), call_tool=_analysis_tools(surface), replay=replay)
    async with client_of(service) as client:
        response = await refresh(client)

    assert_refused(response, "upstream_unavailable")


async def test_without_the_datasets_principal_the_route_says_it_is_not_configured(
    apis: RecordedApis,
) -> None:
    unconfigured = LiveApisClient(
        base_url="http://apis.test",
        live_refresh_principal=LIVE_PRINCIPAL,
        transport=httpx2.MockTransport(apis),
    )
    async with client_of(service_over(apis, Replayer(apis), apis=unconfigured)) as client:
        response = await refresh(client)

    assert_refused(response, "refresh_not_configured")


async def test_a_failed_token_mint_is_upstream_unavailable_and_sends_nothing(
    apis: RecordedApis,
) -> None:
    async def no_token() -> Mapping[str, str]:
        raise ApisAuthError("metadata server answered 500")

    unauthenticated = LiveApisClient(
        base_url="http://apis.test",
        datasets_principal=PRINCIPAL,
        live_refresh_principal=LIVE_PRINCIPAL,
        auth=no_token,
        transport=httpx2.MockTransport(apis),
    )
    async with client_of(service_over(apis, Replayer(apis), apis=unauthenticated)) as client:
        response = await refresh(client)

    assert_refused(response, "upstream_unavailable")
    assert apis.requests == []


# --- time and load --------------------------------------------------------------


async def test_a_step_that_never_ends_is_cut_and_the_request_answers_pending(
    apis: RecordedApis,
) -> None:
    """The deadline stops new steps; a verb already in flight is cut at the hard
    stop, so the request ends on its own."""
    cut = asyncio.Event()

    async def slow_verb(**_: Any) -> Any:
        try:
            await asyncio.Event().wait()
        finally:
            cut.set()

    async def replay(recipe: Mapping[str, Any], *, call_tool: Any, **_: Any) -> Any:
        return await call_tool(name="growth", arguments={})

    service = service_over(
        apis, Replayer(apis), replay=replay, call_tool=slow_verb, deadline_s=0.05, grace_s=0.05
    )
    async with client_of(service) as client, asyncio.timeout(5):
        response = await refresh(client)

    assert (response.status_code, response.json()) == (
        200,
        {"status": "pending", "retry_after_s": 1.0},
    )
    assert cut.is_set()
    assert apis.calls("/render") == []


async def test_requests_over_the_rate_answer_pending_and_reach_nothing(apis: RecordedApis) -> None:
    replayer = Replayer(apis)
    service = service_over(apis, replayer, burst=1, requests_per_s=0.5)
    async with client_of(service) as client:
        first = await refresh(client)
        asked = len(apis.requests)
        second = await refresh(client)

    assert first.json()["status"] == "redrawn"
    assert (second.status_code, second.json()) == (200, {"status": "pending", "retry_after_s": 2.0})
    assert len(apis.requests) == asked


async def test_requests_over_the_in_flight_cap_answer_pending(apis: RecordedApis) -> None:
    other = "cmp_other"
    apis.cards[other] = STORED
    replayer = Replayer(apis)
    replayer.gate = asyncio.Event()
    async with client_of(service_over(apis, replayer, max_in_flight=1)) as client:
        held = asyncio.create_task(refresh(client))
        while replayer.entered == 0:
            await asyncio.sleep(0)
        over = await refresh(client, component_id=other)
        replayer.gate.set()
        first = await held
        after = await refresh(client, component_id=other)

    assert (over.status_code, over.json()) == (200, {"status": "pending", "retry_after_s": 2.0})
    assert first.json()["status"] == "redrawn"
    assert after.json()["status"] == "redrawn"


async def test_a_run_holds_its_in_flight_slot_until_it_ends(apis: RecordedApis) -> None:
    """The cap counts runs. A request joining a run takes no slot, and a run
    whose callers have all gone keeps its slot until it ends."""
    other = "cmp_other"
    apis.cards[other] = STORED
    replayer = Replayer(apis)
    replayer.gate = asyncio.Event()
    service = service_over(apis, replayer, max_in_flight=1)

    first = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    while replayer.entered == 0:
        await asyncio.sleep(0)
    joined = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    await asyncio.sleep(0)
    first.cancel()
    joined.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.gather(first, joined)
    async with asyncio.timeout(5):
        over = await service.answer(component_id=other, revision=1)
    run = service._runs[(CARD, 1, None)]
    replayer.gate.set()
    await run
    after = await service.answer(component_id=other, revision=1)

    assert over.outcome == "pending:in_flight"
    assert run.result().answer.outcome == "redrawn"
    assert after.outcome == "redrawn"
    assert replayer.entered == 2
    assert service._runs == {}


async def test_the_shutdown_ends_the_refresh_runs_before_its_clients_close(
    apis: RecordedApis,
) -> None:
    """A run no request waits on any longer still runs at shutdown. The process
    lifecycle's close ends it before the refresh's `aclose` releases the clients the run
    calls through."""
    replayer = Replayer(apis)
    replayer.gate = asyncio.Event()
    run_ended_at_close: list[bool] = []

    async def close() -> None:
        run_ended_at_close.append(run.done())

    service = service_over(apis, replayer, closers=[close])
    caller = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    while replayer.entered == 0:
        await asyncio.sleep(0)
    run = service._runs[(CARD, 1, None)]
    caller.cancel()
    await asyncio.gather(caller, return_exceptions=True)

    await LIFECYCLE.close()
    await service.aclose()

    assert run_ended_at_close == [True]


async def test_a_request_after_the_shutdown_starts_no_run(apis: RecordedApis) -> None:
    """The process lifecycle closes at shutdown, before the refresh releases the clients
    a run calls through. A request after it starts no run and answers pending,
    retryable at once on another instance."""
    replayer = Replayer(apis)
    service = service_over(apis, replayer)
    await LIFECYCLE.close()

    answer = await service.answer(component_id=CARD, revision=1)

    assert replayer.entered == 0
    assert answer.outcome == "pending:closed"
    assert (answer.status, answer.body) == (200, {"status": "pending", "retry_after_s": 1.0})


@pytest.mark.parametrize("caller", ["waiting", "cancelled"])
async def test_a_request_whose_run_closes_under_it_answers_pending(
    apis: RecordedApis, caller: str
) -> None:
    """The process lifecycle's close cancels a run a request still waits on. The request
    answers pending, retryable at once, since its own wait was not cancelled; a request
    that is itself being cancelled is cancelled."""
    replayer = Replayer(apis)
    replayer.gate = asyncio.Event()
    service = service_over(apis, replayer)
    request = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    while replayer.entered == 0:
        await asyncio.sleep(0)
    if caller == "cancelled":
        request.cancel()

    await LIFECYCLE.close()
    ended = (await asyncio.gather(request, return_exceptions=True))[0]

    if caller == "cancelled":
        assert request.cancelled()
        return
    assert not isinstance(ended, BaseException), ended
    assert ended.outcome == "pending:run_cancelled"
    assert (ended.status, ended.body) == (200, {"status": "pending", "retry_after_s": 1.0})


@pytest.mark.parametrize("caller_left", [True, False])
async def test_a_failed_run_logs_one_error_as_it_ends(
    apis: RecordedApis, caplog: pytest.LogCaptureFixture, caller_left: bool
) -> None:
    """A run that fails outside the failures it turns into answers is logged once as it
    ends, on this module's logger, with its exception, whether every caller has gone
    or one still waits; a caller still waiting also raises the failure to its own
    handler."""
    replayer = Replayer(apis, RuntimeError("replayer fault"))
    replayer.gate = asyncio.Event()
    service = service_over(apis, replayer)

    caller = asyncio.create_task(service.answer(component_id=CARD, revision=1))
    while replayer.entered == 0:
        await asyncio.sleep(0)
    run = service._runs[(CARD, 1, None)]
    if caller_left:
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
    with caplog.at_level(logging.ERROR, logger="harness.studio.refresh"):
        replayer.gate.set()
        with pytest.raises(RuntimeError):
            await run
        if not caller_left:
            with pytest.raises(RuntimeError):
                await caller
        await asyncio.sleep(0)

    errors = [
        record
        for record in caplog.records
        if record.name == "harness.studio.refresh" and record.levelno == logging.ERROR
    ]
    assert len(errors) == 1
    for error in errors:
        assert isinstance(error.exc_info, tuple)
        assert isinstance(error.exc_info[1], RuntimeError)


async def test_concurrent_requests_for_one_card_share_one_replay(apis: RecordedApis) -> None:
    replayer = Replayer(apis)
    replayer.gate = asyncio.Event()
    async with client_of(service_over(apis, replayer)) as client:
        requests = [asyncio.create_task(refresh(client)) for _ in range(6)]
        while replayer.entered == 0:
            await asyncio.sleep(0)
        # Every request has read the map of runs before the one replay ends.
        for _ in range(50):
            await asyncio.sleep(0)
        replayer.gate.set()
        responses = await asyncio.gather(*requests)

    assert [response.json() for response in responses] == [
        {"status": "redrawn", "render": RECORDED_RENDER}
    ] * 6
    assert replayer.entered == 1
    assert [request.method for request in apis.calls("/components/")] == ["GET", "POST"]
    assert apis.rendered_on() == [REPLAYED]


# --- the service built from settings --------------------------------------------


async def test_on_cloud_run_both_dfo_apis_clients_share_one_id_token_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("K_SERVICE", "dfo-dev-ai")
    monkeypatch.setenv("DFO_APIS_URL", "https://presentation-env-only.a.run.app/")
    service = build_live_refresh(
        settings=Settings(
            live_refresh_principal=LIVE_PRINCIPAL,
            dfo_apis_url="https://dfo-dev-apis-abc123.a.run.app/",
        )
    )
    try:
        assert str(service._apis._client.base_url).rstrip("/") == (
            "https://dfo-dev-apis-abc123.a.run.app"
        )
        auth = service._apis._auth
        assert isinstance(auth, IdTokenProvider)
        assert auth.audience == "https://dfo-dev-apis-abc123.a.run.app"
    finally:
        await service.aclose()


async def test_the_refresh_reaches_a_verb_through_the_vouched_executor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A verb call reaches the child through `VouchedExecutor.raw_call` and opens no
    MCP HTTP transport."""
    refuse_mcp_http(monkeypatch)
    reached: list[str] = []
    real = VouchedExecutor.raw_call

    async def spying(self: VouchedExecutor, tool: str, *args: Any, **kwargs: Any) -> Any:
        reached.append(tool)
        return await real(self, tool, *args, **kwargs)

    monkeypatch.setattr(VouchedExecutor, "raw_call", spying)
    service = build_live_refresh(settings=Settings(live_refresh_principal=LIVE_PRINCIPAL))
    try:
        # The schema refuses these arguments, which is an answer, not a failure.
        answer = await service.call_tool(name="growth", arguments={})
    finally:
        await service.aclose()

    assert reached == ["growth"]
    assert answer.is_error


@pytest.mark.parametrize("enabled", [False, True])
async def test_native_refresh_reads_the_requested_live_drawing(
    apis: RecordedApis, enabled: bool
) -> None:
    component_id = "comp_" + "3" * 26
    dataset = "spec_" + "1" * 32
    saved = "cv_" + "2" * 32
    drawn = "cv_" + "3" * 32
    requests: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        assert request.method == "GET"
        assert request.url.path == f"/v2/components/{component_id}"
        assert request.url.params["revision"] == "1"
        return httpx2.Response(
            200,
            json={
                "id": component_id,
                "revision": 1,
                "source": {"dataset": dataset},
                "drawn_on": {"version": drawn},
                "revisions": [{"version": saved, "revision": 1}],
                "payload": {
                    "chart": {
                        "stored_intent": {},
                        "resolved_payload": {"component_id": component_id, "revision": 1},
                        "fact_summary": {},
                    }
                },
            },
        )

    settings = SETTINGS.model_copy(update={"v2_components_enabled": enabled})
    async with LiveApisClient(
        base_url="http://apis", native_components=enabled, transport=httpx2.MockTransport(reply)
    ) as native:
        service = service_over(apis, Replayer(apis), apis=native, native_components=enabled)
        async with client_of(service, settings=settings) as client:
            response = await refresh(client, component_id=component_id)

    if not enabled:
        assert_refused(response, "request_invalid")
        assert not requests
        return
    assert len(requests) == 1
    assert response.status_code == 200
    assert response.json()["status"] == "redrawn"
    assert response.json()["render"]["frame"] == {"spec_id": dataset, "content_version": drawn}


def _visitor_jwt(visitor: str, ttl: int) -> str:
    claims = json.dumps({"sub": visitor, "exp": int(time.time()) + ttl, "tier": "user"})
    return f"header.{base64.urlsafe_b64encode(claims.encode()).decode().rstrip('=')}.signature"


async def test_a_native_refresh_reads_the_card_as_the_visitor_who_asks(
    apis: RecordedApis, caplog: pytest.LogCaptureFixture
) -> None:
    """A card its owner has not published is drawn for the owner alone, also when every
    request arrives at once. A sign-in that ran out, or none, reads as anyone may."""
    component_id = "comp_" + "3" * 26
    owner, other = _visitor_jwt("owner", 120), _visitor_jwt("other", 120)
    read_as: list[str | None] = []

    async def reply(request: httpx2.Request) -> httpx2.Response:
        read_as.append(request.headers.get("authorization"))
        await asyncio.sleep(0.01)
        if request.headers.get("authorization") == f"Bearer {owner}":
            return httpx2.Response(200, json={"id": component_id, "revision": 1})
        return problem_response("not_found")

    async def ask(client: httpx2.AsyncClient, *tokens: str) -> int:
        response = await client.post(
            "/api/studio/refresh",
            json={"component_id": component_id, "revision": 1},
            headers=[
                ("Authorization", f"Bearer {LIVE_PRINCIPAL}"),
                *((VISITOR_TOKEN_HEADER, token) for token in tokens),
            ],
        )
        return response.status_code

    settings = SETTINGS.model_copy(update={"v2_components_enabled": True})
    with caplog.at_level(logging.DEBUG):
        async with LiveApisClient(
            base_url="http://apis", native_components=True, transport=httpx2.MockTransport(reply)
        ) as native:
            service = service_over(apis, Replayer(apis), apis=native, native_components=True)
            async with client_of(service, settings=settings) as client:
                statuses = await asyncio.gather(
                    ask(client, owner),
                    ask(client, owner),
                    ask(client, other),
                    ask(client),
                    ask(client, _visitor_jwt("owner", 5)),
                    ask(client, owner, owner),
                )

    assert statuses == [200, 200, 422, 422, 422, 422]
    assert sorted(read_as, key=str) == sorted([f"Bearer {owner}", f"Bearer {other}", None], key=str)
    assert owner not in caplog.text
