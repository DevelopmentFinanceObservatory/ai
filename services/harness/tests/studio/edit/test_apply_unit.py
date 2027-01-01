"""A card's unit, years or places changed through `POST /api/studio/turn`.

The first turn draws one card on France's aid to Kenya. A later `apply_unit` redraws the card in its
slot with no model call.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import copy
import hashlib
import json
import logging
import re
from collections.abc import AsyncIterator, Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, override

import httpx2
import pytest
from common.apis.edit import DatasetEdit
from common.apis.errors import ROUTE_GROUP_ABSENT, LiveApisError
from common.mcp.meta_keys import SEARCH_ANSWER_META_KEY
from common.mcp.refusal import RetryMode
from common.moves import jev
from common.service.caller import CALLER_HEADER, current_end_caller
from dfo_frame_grammar import Frame
from harness.cards.charts import rows as frame_rows
from harness.cards.charts.binding import FrameColumns
from harness.cards.charts.cuts import CardRecord, Cut, CutTitle, Ranking
from harness.cards.charts.facts import ChartFacts, ChartIntent, Placement
from harness.cards.charts.read_protocol import decide_with_reads
from harness.cards.charts.revise import revised_request
from harness.cards.frames.provenance import (
    CARD_LINEAGE_KEY,
    CardLineage,
    ProvenanceInput,
    ProvenanceStore,
)
from harness.cards.plan_card.sentences import failure_cause
from harness.cards.units import card as card_unit
from harness.cards.units import changes as changes_
from harness.cards.units.card import UnitCard
from harness.cards.units.moves import UNIT_GONE_NOTE, ChangeMove
from harness.cards.units.place_options import (
    PLACE_OPTIONS_TTL_S,
    ApisPlaceOptions,
    PlacesNotServedError,
)
from harness.cards.units.price_decisions import decided, part_identity
from harness.cards.units.series import Served
from harness.cards.units.switch import UnitResubmitted
from harness.pipeline.contracts import HarnessCode
from harness.pipeline.surface.context import current_conversation_id
from harness.pipeline.surface.tool_surface import (
    ProgressCallback,
    ToolCallResult,
    ToolSurfaceUnavailableError,
)
from harness.plan.search.dataset_definition import definition_role, read_dataset_definition
from harness.plan.search.envelope import ANSWER_ENTRY_KEY
from harness.plan.state.plan_slots import WindowedPin
from harness.settings import Settings
from harness.studio.edit import decide, gate
from harness.studio.edit import reads as reads_
from harness.studio.edit.decide import _redrawn_edit, redrawn
from harness.studio.edit.gate import redrawn_intent
from harness.studio.edit.reads import FETCHED_KEY
from harness.studio.edit.titles import _composed_title, changed_title
from harness.studio.translate.fatal import failure_detail
from harness.tools import charts
from harness.turn.conversation.digest import PLAN_LINK_KEY, card_record
from harness.turn.conversation.state import ConversationState
from harness.turn.conversation.store.store import StudioStore
from harness.turn.segment import DatabaseUnavailable
from harness.turn.slots.frames import frame_id_for
from harness.turn.slots.units import price_decision
from harness.wire.cards import CompositionManifest
from harness.wire.frames import PlanLink
from harness.wire.requests import TurnRequest
from harness.wire.units import (
    CardChanges,
    PlaceOption,
    PlacesChange,
    PlacesOffer,
    UnitChoice,
    WindowChange,
)
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit import identity_v2
from testkit.harness.chart_limits import LIMITS, admit
from testkit.harness.data_mcp_definitions import (
    DataMcpDefinitions,
    SearchStub,
    StubDataset,
    price_edit,
    serving_apis,
)
from testkit.harness.scripted_genai import call_part, text_part
from testkit.harness.scripted_tools import (
    CannedSearch,
    chart,
    fetch_call,
    make_charts_call,
    search_call,
)
from testkit.harness.studio_routes import AUTH
from testkit.harness.turn_driver import CONVERSATION
from testkit.v2_contract import problem_response

from ...support.graph.scope_scenarios import _hashed_scope, _switched_answer, switch_datasets
from ...support.pipeline.version_results import version_facts, version_result
from ...support.studio.apply_unit import (
    CONSTANT_2023,
    RECIPIENTS,
    REF,
    SERVED_IDENTITY,
    SPEC,
    SUMMED,
    TITLE,
    TYPE,
    UGANDA,
    YEARS,
    Answers,
    Changer,
    Places,
    Search,
    WindowCopies,
    answer,
    apply_body,
    change_body,
    change_move,
    default_series,
    described_component,
    first_turn,
    first_turn_results,
    in_units,
    spec_block,
    spec_part,
    stored_id,
    usd_currency,
    written_component,
)
from ...support.studio.failure_text import classed_sentence
from ...support.studio.studio_app import (
    PRINCIPAL,
    VIEW,
    ScriptedExecutor,
    app_client,
    build_app,
    chip_body,
    frame_of,
    interrupt_body,
    leave,
    mutation_body,
    post_stop,
    stream_frames,
    studio_turn_body,
    turn_endpoint,
    view_with,
)
from ...support.tools.orchestrator_tools import FRANCE_KENYA_NET, fetch_edit
from ...support.years_with_data import with_years_held


async def test_a_card_drawn_on_a_converted_spec_offers_its_units(pg_engine: AsyncEngine) -> None:
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        engine=pg_engine,
    )
    async with app_client(app) as client:
        frames = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 0}, headers=AUTH
        )

    created = frame_of(frames, "component.created")
    assert created["unit_change"]["spec_id"] == created["provenance"]["inputs"][0]["spec_id"]
    assert created["unit_change"]["offer"]["start"] == {"currency": "USD", "prices": "current"}
    assert [c["code"] for c in created["unit_change"]["offer"]["currencies"]] == ["USD"]
    ((card,),) = [closed["cards"] for closed in read.json()["closed_since"]]
    assert card["component_id"] == created["component_id"]
    assert card["unit_change"] == created["unit_change"]
    assert "replaces" not in card


async def test_a_unit_change_redraws_the_card_in_its_slot_and_records_the_new_spec(
    pg_engine: AsyncEngine,
) -> None:
    search = Search()
    executor = ScriptedExecutor(first_turn_results())
    app = build_app(
        *first_turn(),
        resolver=Answers(search=search),
        executor=executor,
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool the change reads
        engine=pg_engine,
    )
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        new_spec: str | None = None
        first_calls = len(executor.calls)
        plan = PlanLink(plan_version_id="plan_a", plan_step_id="sum")
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE conversation_components SET entry = entry || CAST(:link AS jsonb) "
                    "WHERE component_id = 'cmp_01unit0001'"
                ),
                {"link": json.dumps({PLAN_LINK_KEY: plan})},
            )

        async def answer(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
            nonlocal new_spec
            executor.calls.append({"tool": tool, "args": args})
            if tool == "describe_component":
                return described_component("cmp_01unit0001", REF, TITLE)
            if tool == "describe_frame":
                return VIEW
            if tool == "get_data":
                new_spec = args["spec_id"]
                return {"outcome": "ok", "frame_refs": [_new_ref(new_spec)], "summary": "fetched"}
            assert tool == "write_component"
            assert new_spec is not None
            return written_component("cmp_01unit0002", _new_ref(new_spec), args["intent"]["title"])

        app.state.studio.recorder._executor = answer
        frames = await stream_frames(
            client, "/api/studio/turn", apply_body("cmp_01unit0001", SPEC, CONSTANT_2023)
        )
        read = await client.get(
            "/api/studio/state",
            params={"conversation_id": CONVERSATION, "since": 1},
            headers=AUTH,
        )

    assert new_spec is not None and new_spec != SPEC
    calls = executor.calls[first_calls:]
    assert [call["tool"] for call in calls] == [
        "describe_component",
        "get_data",
        "describe_frame",
        "write_component",
    ]
    # A plain read of the version, as the card's was.
    assert calls[1]["args"] == {"spec_id": new_spec}
    assert calls[3]["args"]["intent"]["frame_ref"] == _new_ref(new_spec)
    assert calls[3]["args"]["intent"]["title"] == "France's aid to Kenya, constant 2023 US dollars"
    assert search.posted[0] == {"base": SPEC, "set": {"unit": CONSTANT_2023}}

    created = frame_of(frames, "component.created")
    assert created["unit_change"]["spec_id"] == new_spec
    assert created["unit_change"]["offer"]["start"] == CONSTANT_2023
    produced = [f for f in frames if f["event"] == "activity.step" and f.get("produced")]
    assert [f["step_id"] for f in produced] == ["u3"]
    # The redrawn card names the plan step the replaced card came from.
    assert created["created_from"] == {"step_id": "u3", **plan}
    manifest = frame_of(frames, "done")["composition"]
    assert [block["component_id"] for block in manifest["blocks"]] == ["cmp_01unit0002"]
    assert [f["event"] for f in frames[-2:]] == ["suggestions", "done"]
    assert "message.complete" not in [f["event"] for f in frames]

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert conversation.components["cmp_01unit0002"][PLAN_LINK_KEY] == plan
    record = conversation.turns[-1]
    assert record["user"] == (f"Changed {TITLE} to constant 2023 US dollars ({new_spec}).")
    assert record["assistant"] == "The card now shows constant 2023 US dollars."
    assert [r["spec_id"] for r in record["readings"]] == [new_spec]
    assert new_spec in record["specs"]
    recalled = conversation.recall_part(part="canvas", component_id="cmp_01unit0002")
    assert "replaces" not in recalled

    # No reply, and the change in words with no spec_id.
    shown = f"Change {TITLE} to constant 2023 US dollars."
    (closed,) = read.json()["closed_since"]
    assert (closed["user_message"], closed["reply"]) == (shown, "")
    assert read.json()["turn"]["user_message"] == shown
    # The card names the one it replaced and has its unit offer, so a page that never got the frame
    # draws the same card.
    (card,) = closed["cards"]
    assert (card["component_id"], card["replaces"]) == ("cmp_01unit0002", "cmp_01unit0001")
    assert card["unit_change"] == created["unit_change"]


@pytest.mark.parametrize(
    ("unread", "offered"), [(False, ["USD", "EUR"]), (True, ["USD"])], ids=["read", "unread"]
)
async def test_a_unit_change_reads_the_new_datasets_currencies_for_the_redrawn_card(
    pg_engine: AsyncEngine, unread: bool, offered: list[str]
) -> None:
    """It lists euros on route 7. Where route 7 does not answer, the part's units are offered."""
    euros = {**usd_currency("x"), "id": "EUR", "label": "Euros"}
    search = Search(
        currencies=lambda dataset_id: (
            usd_currency(dataset_id),
            {
                **euros,
                "edits": [
                    price_edit(
                        "constant",
                        {
                            "base": dataset_id,
                            "set": {
                                "unit": {
                                    "currency": "EUR",
                                    "prices": "constant",
                                    "base_year": 2023,
                                }
                            },
                        },
                    )
                ],
            },
        )
    )
    executor = ScriptedExecutor(first_turn_results())
    app = build_app(
        *first_turn(),
        resolver=Answers(search=search),
        executor=executor,
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool the change reads
        engine=pg_engine,
    )

    async def apis(request: httpx2.Request) -> httpx2.Response:
        if unread and request.url.path.endswith("/options") and SPEC not in request.url.path:
            return problem_response("service_unavailable")
        return await search.search(request)

    async with serving_apis(apis), app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        new_spec: str | None = None

        async def answer(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
            nonlocal new_spec
            if tool == "describe_component":
                return described_component("cmp_01unit0001", REF, TITLE)
            if tool == "describe_frame":
                return VIEW
            if tool == "get_data":
                new_spec = args["spec_id"]
                return {"outcome": "ok", "frame_refs": [_new_ref(new_spec)], "summary": "fetched"}
            assert tool == "write_component"
            assert new_spec is not None
            return written_component("cmp_01unit0002", _new_ref(new_spec), args["intent"]["title"])

        app.state.studio.recorder._executor = answer
        frames = await stream_frames(
            client, "/api/studio/turn", apply_body("cmp_01unit0001", SPEC, CONSTANT_2023)
        )

    created = frame_of(frames, "component.created")
    assert created["unit_change"]["spec_id"] == new_spec
    assert [c["code"] for c in created["unit_change"]["offer"]["currencies"]] == offered


async def test_a_held_card_offers_no_unit_change(pg_engine: AsyncEngine) -> None:
    """The route refuses a card that has no block."""
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        engine=pg_engine,
    )
    async with app_client(app) as client:
        frames = await stream_frames(
            client,
            "/api/studio/turn",
            {**studio_turn_body("France's aid to Kenya"), "auto_add": False},
        )

    assert "unit_change" not in frame_of(frames, "component.created")


async def test_a_redraw_the_platform_refuses_leaves_the_card_unchanged(
    pg_engine: AsyncEngine,
) -> None:
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool the change reads
        engine=pg_engine,
    )

    async def answer(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        if tool == "describe_component":
            return described_component("cmp_01unit0001", REF, TITLE)
        if tool == "get_data":
            return {"outcome": "ok", "frame_refs": [_new_ref(args["spec_id"])], "summary": "ok"}
        return {"outcome": "refused", "refusal": {"code": "intent_invalid", "message": "no"}}

    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = answer
        frames = await stream_frames(
            client, "/api/studio/turn", apply_body("cmp_01unit0001", SPEC, CONSTANT_2023)
        )

    assert frame_of(frames, "message.complete")["text"].startswith("The card is unchanged.")
    failed = [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    assert [f["step_id"] for f in failed] == ["u3"]
    manifest = frame_of(frames, "done")["composition"]
    assert [block["component_id"] for block in manifest["blocks"]] == ["cmp_01unit0001"]


async def test_a_second_unit_change_works_on_a_reopened_conversation(
    pg_engine: AsyncEngine,
) -> None:
    """The other instance has none of the first one's process state."""
    search = Search()
    app = build_app(
        *first_turn(),
        resolver=Answers(search=search),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool the change reads
        engine=pg_engine,
    )
    specs: list[str] = []
    ids = iter(["cmp_01unit0002", "cmp_01unit0003"])

    async def answer(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        if tool == "describe_component":
            ref = _new_ref(specs[-1]) if specs else REF
            return described_component(args["component_id"], ref, "France's aid to Kenya")
        if tool == "describe_frame":
            return VIEW
        if tool == "get_data":
            specs.append(args["spec_id"])
            return {"outcome": "ok", "frame_refs": [_new_ref(args["spec_id"])], "summary": "ok"}
        return written_component(next(ids), _new_ref(specs[-1]), args["intent"]["title"])

    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = answer
        first = await stream_frames(
            client, "/api/studio/turn", apply_body("cmp_01unit0001", SPEC, CONSTANT_2023)
        )
    redrawn = frame_of(first, "component.created")

    other = build_app(
        resolver=CannedSearch(),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool the change reads
        engine=pg_engine,
        store=StudioStore(pg_engine),
    )
    other.state.studio.recorder._executor = answer
    unit = {"currency": "USD", "prices": "constant", "base_year": 2010}
    async with app_client(other) as client:
        second = await stream_frames(
            client,
            "/api/studio/turn",
            apply_body(redrawn["component_id"], redrawn["unit_change"]["spec_id"], unit),
        )

    created = frame_of(second, "component.created")
    assert created["component_id"] == "cmp_01unit0003"
    assert created["unit_change"]["offer"]["start"] == unit
    manifest = frame_of(second, "done")["composition"]
    assert [block["component_id"] for block in manifest["blocks"]] == ["cmp_01unit0003"]


@pytest.fixture(autouse=True)
async def _window_copies() -> AsyncIterator[WindowCopies]:
    """As the process's client, unless a test installs another."""
    async with serving_apis(WindowCopies()) as copies:  # a transport handler, as `SearchStub` is
        yield copies


def _new_ref(spec_id: str) -> dict[str, str]:
    return {"spec_id": spec_id, "content_version": "cv_" + "5" * 32}


_CURRENT = {"currency": "USD", "prices": "current"}


@pytest.mark.parametrize(
    ("decision", "answers", "unit"),
    [
        ("answer", {"q1": {"kind": "unit", **CONSTANT_2023}}, CONSTANT_2023),
        ("skip", None, CONSTANT_2023),
        ("answer", {"q1": {"kind": "unit", **_CURRENT}}, _CURRENT),
    ],
    ids=["unit-answer", "skip", "served-unit"],
)
async def test_a_card_drawn_after_a_unit_question_offers_its_units(
    pg_engine: AsyncEngine,
    decision: str,
    answers: dict[str, Any] | None,
    unit: dict[str, Any],
) -> None:
    """A skip goes on in the unit the question started on. An unserved one is re-read by Search."""
    search = Search()

    def spec_id() -> str:
        return search.stored(search.posted[-1]) if search.posted else SPEC

    def draw(_: Any) -> Any:
        return make_charts_call(
            chart(frame_id_for(_new_ref(spec_id())), type_="stat_card", title=TITLE)
        )

    async def answer(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        if tool == "describe_frame":
            return VIEW
        if tool == "describe_component":
            return described_component(args["component_id"], _new_ref(spec_id()), TITLE)
        if tool == "get_data":
            return {"outcome": "ok", "frame_refs": [_new_ref(args["spec_id"])], "summary": "ok"}
        assert tool == "write_component"
        component_id = "cmp_01unit0002" if "unit_card" in drawn else "cmp_01unit0001"
        drawn["unit_card"] = component_id
        return written_component(component_id, args["intent"]["frame_ref"], args["intent"]["title"])

    drawn: dict[str, str] = {}
    app = build_app(
        search_call("aid from France to Kenya"),
        call_part("ask_user", {"questions": [{"question": "In which prices?", "unit_of": SPEC}]}),
        lambda _: fetch_call(spec_id(), stat_vars="sum"),
        draw,
        text_part("Here is the card."),
        resolver=Answers(search=search),
        definition_surface=search,
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool the change reads
        engine=pg_engine,
    )
    app.state.studio.recorder._executor = answer
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        elicitation = frame_of(first, "elicitation.request")
        frames = await stream_frames(
            client,
            "/api/studio/interrupt",
            interrupt_body(elicitation["interrupt_id"], decision, answers=answers),
        )
        read, reread = (
            spec_id(),
            [p["set"]["unit"] for p in search.posted],
        )
        created = frame_of(frames, "component.created")
        changed = await stream_frames(
            client,
            "/api/studio/turn",
            apply_body(
                created["component_id"], read, _CURRENT if unit != _CURRENT else CONSTANT_2023
            ),
        )

    assert reread == ([] if unit == _CURRENT else [unit])
    assert created["unit_change"]["spec_id"] == created["provenance"]["inputs"][0]["spec_id"]
    assert created["unit_change"]["spec_id"] == read
    assert created["unit_change"]["offer"]["start"] == unit
    redrawn = frame_of(changed, "component.created")
    assert redrawn["component_id"] == "cmp_01unit0002"
    assert redrawn["unit_change"]["offer"]["start"] != unit


@pytest.mark.parametrize(
    ("component_id", "spec_id", "unit", "constraint", "pointer"),
    [
        ("cmp_01gone0000", SPEC, CONSTANT_2023, "scope_choice_stale", "/apply_unit"),
        (
            "cmp_01unit0001",
            "spec_" + "f" * 32,
            CONSTANT_2023,
            "scope_choice_stale",
            "/apply_unit",
        ),
        (
            "cmp_01unit0001",
            SPEC,
            {"currency": "EUR", "prices": "current"},
            "unit_not_offered",
            "/apply_unit/unit",
        ),
        (
            "cmp_01unit0001",
            SPEC,
            {"currency": "USD", "prices": "current"},
            "unit_not_offered",
            "/apply_unit/unit",
        ),
    ],
    ids=["card-gone", "other-spec", "currency-not-offered", "unit-it-shows"],
)
async def test_a_unit_change_that_cannot_apply_is_refused_before_the_stream(
    pg_engine: AsyncEngine,
    component_id: str,
    spec_id: str,
    unit: dict[str, Any],
    constraint: str,
    pointer: str,
) -> None:
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results(), strict=True),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- never called here
        engine=pg_engine,
    )
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        response = await client.post(
            "/api/studio/turn", json=apply_body(component_id, spec_id, unit), headers=AUTH
        )

    assert response.status_code == 422
    body = response.json()
    assert (body["constraint_id"], body["pointer"]) == (constraint, pointer)
    assert len(app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns) == 1


_SIBLING_TITLE = "France's aid to Kenya by sector"
# The user's title from Edit Card, which the platform's stored intent has.
_EDITED_TITLE = "What France gives Kenya, current US dollars"


def _two_cards_app(pg_engine: AsyncEngine) -> Any:
    return build_app(
        search_call("aid from France to Kenya"),
        fetch_call(SPEC, stat_vars="sum"),
        make_charts_call(
            chart(frame_id_for(REF), type_=TYPE, title=TITLE),
            chart(frame_id_for(REF), type_=TYPE, title=_SIBLING_TITLE),
        ),
        text_part("Here are the cards."),
        resolver=Answers(),
        executor=ScriptedExecutor(
            [
                {"outcome": "ok", "frame_refs": [REF], "summary": "fetched"},
                VIEW,
                written_component("cmp_01unit0001", REF, TITLE),
                written_component("cmp_01unit0009", REF, _SIBLING_TITLE),
            ]
        ),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool the change reads
        engine=pg_engine,
    )


def _redraw(
    *, before_fetch: Any = None, before_write: Any = None, calls: list[str] | None = None
) -> Any:
    """`before_fetch` and `before_write` run first, at the new unit's fetch and the redraw's write."""

    async def answer(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        if calls is not None:
            calls.append(tool)
        if tool == "describe_component":
            return described_component("cmp_01unit0001", REF, _EDITED_TITLE)
        if tool == "describe_frame":
            return VIEW
        if tool == "get_data":
            if before_fetch is not None:
                await before_fetch()
            return {"outcome": "ok", "frame_refs": [_new_ref(args["spec_id"])], "summary": "ok"}
        assert tool == "write_component"
        if before_write is not None:
            await before_write()
        return written_component(
            "cmp_01unit0002", args["intent"]["frame_ref"], args["intent"]["title"]
        )

    return answer


@pytest.mark.parametrize(
    ("hint", "kept"),
    [
        ("row", [{"type": "row", "members": ["cmp_01unit0002", "cmp_01unit0009"]}]),
        ("comparison", []),
    ],
    ids=["row-names-the-new-card", "comparison-drops-it"],
)
async def test_a_unit_change_keeps_the_sibling_and_the_cards_own_canvas_state(
    pg_engine: AsyncEngine, hint: str, kept: list[dict[str, Any]]
) -> None:
    """A comparison hint aligns units, so the card leaves it."""
    app = _two_cards_app(pg_engine)
    note = {
        "subtitle": "Current US dollars",
        "description": "Gross disbursements.",
        "y_label": "USD, current prices",
    }
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        manifest = frame_of(first, "done")["composition"]
        arranged = await client.post(
            "/api/studio/composition",
            json=mutation_body(
                manifest,
                [
                    {"op": "pin", "component_id": "cmp_01unit0001"},
                    {"op": "set_card_meta", "component_id": "cmp_01unit0001", "meta": note},
                    {
                        "op": "set_layout_hints",
                        "layout_hints": [
                            {"type": hint, "members": ["cmp_01unit0001", "cmp_01unit0009"]}
                        ],
                    },
                ],
            ),
            headers=AUTH,
        )
        assert arranged.status_code == 200
        app.state.studio.recorder._executor = _redraw()
        frames = await stream_frames(
            client, "/api/studio/turn", apply_body("cmp_01unit0001", SPEC, CONSTANT_2023)
        )

    created = frame_of(frames, "component.created")
    assert (created["component_id"], created["replaces"]) == ("cmp_01unit0002", "cmp_01unit0001")
    before = {block["component_id"]: block for block in arranged.json()["blocks"]}
    after = frame_of(frames, "done")["composition"]
    new, sibling = after["blocks"]
    assert sibling == before["cmp_01unit0009"]
    assert new["component_id"] == "cmp_01unit0002"
    assert (new["pinned"], new["meta"]) == (
        True,
        {
            "subtitle": "Constant 2023 US dollars",
            "description": "Gross disbursements.",
            "y_label": "USD, constant 2023 prices",
        },
    )
    assert new["title"] == "What France gives Kenya, constant 2023 US dollars"
    assert after["layout_hints"] == kept


async def test_a_unit_change_whose_canvas_write_fails_publishes_no_card(
    pg_engine: AsyncEngine,
) -> None:
    app = _two_cards_app(pg_engine)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = _redraw()

        async def unavailable(*_: Any, **__: Any) -> Any:
            raise DatabaseUnavailable("the canvas could not be written")

        app.state.studio.store.change_canvas = unavailable
        frames = await stream_frames(
            client, "/api/studio/turn", apply_body("cmp_01unit0001", SPEC, CONSTANT_2023)
        )

    events = [frame["event"] for frame in frames]
    assert "component.created" not in events
    assert not [f for f in frames if f["event"] == "activity.step" and f.get("produced")]
    assert events[-1] == "error"


async def test_a_card_removed_while_its_unit_changes_is_refused_and_nothing_is_published(
    pg_engine: AsyncEngine,
) -> None:
    """The swap finds no slot under the canvas lock."""
    app = _two_cards_app(pg_engine)
    store: StudioStore = app.state.studio.store

    async def remove() -> None:
        def without(manifest: CompositionManifest | None, _: Any) -> CompositionManifest:
            assert manifest is not None
            blocks = [b for b in manifest.blocks if b.component_id != "cmp_01unit0001"]
            return manifest.model_copy(update={"blocks": blocks, "revision": manifest.revision + 1})

        await store.mutate_composition(PRINCIPAL, CONVERSATION, without)

    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = _redraw(before_write=remove)
        frames = await stream_frames(
            client, "/api/studio/turn", apply_body("cmp_01unit0001", SPEC, CONSTANT_2023)
        )

    assert "component.created" not in [frame["event"] for frame in frames]
    failed = [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    assert [(f["step_id"], f["detail"]) for f in failed] == [("u3", UNIT_GONE_NOTE)]
    assert frame_of(frames, "message.complete")["text"] == UNIT_GONE_NOTE
    blocks = frame_of(frames, "done")["composition"]["blocks"]
    assert [block["component_id"] for block in blocks] == ["cmp_01unit0009"]
    conversation = store.current(PRINCIPAL, CONVERSATION)
    assert conversation is not None
    assert "cmp_01unit0002" not in conversation.components
    # The card written off the canvas stays the conversation's.
    assert "cmp_01unit0002" in conversation.write_tokens


async def test_a_card_removed_before_its_redraw_is_refused_and_never_written(
    pg_engine: AsyncEngine,
) -> None:
    app = _two_cards_app(pg_engine)
    store: StudioStore = app.state.studio.store

    async def remove() -> None:
        def without(manifest: CompositionManifest | None, _: Any) -> CompositionManifest:
            assert manifest is not None
            blocks = [b for b in manifest.blocks if b.component_id != "cmp_01unit0001"]
            return manifest.model_copy(update={"blocks": blocks, "revision": manifest.revision + 1})

        await store.mutate_composition(PRINCIPAL, CONVERSATION, without)

    calls: list[str] = []
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = _redraw(before_fetch=remove, calls=calls)
        frames = await stream_frames(
            client, "/api/studio/turn", apply_body("cmp_01unit0001", SPEC, CONSTANT_2023)
        )

    assert calls == ["describe_component", "get_data"]
    assert "component.created" not in [frame["event"] for frame in frames]
    failed = [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    assert [(f["step_id"], f["detail"]) for f in failed] == [("u3", UNIT_GONE_NOTE)]
    assert frame_of(frames, "message.complete")["text"] == UNIT_GONE_NOTE


_SRC = Path(__file__).resolve().parents[3] / "src"
# The frames a Studio turn pauses on.
_PAUSING_FRAMES = {"PlanProposed", "PlanVersioned", "ElicitationRequest"}


def _replaces_set_in(tree: ast.Module) -> set[str]:
    """By a keyword, a dict key, a subscript store or an attribute store."""
    found: set[str] = set()
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for node in ast.walk(function):
            keyed = isinstance(node, ast.Dict) and any(
                isinstance(key, ast.Constant) and key.value == "replaces" for key in node.keys
            )
            stored = (
                isinstance(node, ast.Subscript)
                and isinstance(node.ctx, ast.Store)
                and isinstance(node.slice, ast.Constant)
                and node.slice.value == "replaces"
            ) or (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store)
                and node.attr == "replaces"
            )
            if keyed or stored or (isinstance(node, ast.keyword) and node.arg == "replaces"):
                found.add(function.name)
    return found


@pytest.mark.parametrize(
    "source",
    [
        "def f(e):\n    return e.model_copy(update={'replaces': 'c1'})",
        "def f(e):\n    return Created(replaces='c1')",
        "def f(e):\n    e['replaces'] = 'c1'",
        "def f(e):\n    e.replaces = 'c1'",
    ],
    ids=["dict-key", "keyword", "subscript-store", "attribute-store"],
)
def test_the_replaces_guard_finds_every_way_of_setting_it(source: str) -> None:
    """The guard below must not miss a new route setting it."""
    assert _replaces_set_in(ast.parse(source)) == {"f"}


def test_a_card_replaces_another_only_on_the_edit_routes_which_never_pause() -> None:
    """The client has no record of a removal across a pause, so a card removed before one must never
    be replaced once the turn resumes.

    `swapped` and `_swap_frames` alone set `replaces`, in a module that names no pausing frame.
    """
    setting = {
        f"{path.relative_to(_SRC)}:{name}"
        for path in sorted(_SRC.rglob("*.py"))
        for name in _replaces_set_in(ast.parse(path.read_text()))
    }
    edit = [
        ast.parse((_SRC / "harness" / "studio" / "edit" / f"{module}.py").read_text())
        for module in ("change", "titles", "events", "gate", "reads", "swap", "decide")
    ]
    named = {
        node.id if isinstance(node, ast.Name) else node.attr
        for tree in edit
        for node in ast.walk(tree)
        if isinstance(node, ast.Name | ast.Attribute)
    } | {
        alias.name
        for tree in edit
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }

    assert setting == {
        "harness/studio/routes/reads.py:_stored_card",
        "harness/studio/edit/events.py:_swap_frames",
        "harness/studio/edit/reads.py:swapped",
    }
    assert not named & _PAUSING_FRAMES


def test_a_converted_unit_never_reaches_a_change_edit_as_a_facet() -> None:
    facets = {"provenance": {"ref": "CRS"}, "unit": {"ref": "USD/constant/2024/donor"}}

    assert gate._decision_unit_facets({}, SPEC, None, facets) == {"provenance": {"ref": "CRS"}}


def _changes_app(pg_engine: AsyncEngine, **members: Any) -> Any:
    return build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a unit change reads
        engine=pg_engine,
        **members,
    )


async def test_a_card_offers_its_years_and_a_change_of_years_redraws_it_over_them(
    pg_engine: AsyncEngine,
) -> None:
    """Search serves the spec from 1978 to 2024, and the card draws 2015 to 2023."""
    app = _changes_app(pg_engine)
    changer = Changer()
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        offered = frame_of(first, "component.created")["card_changes"]
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 1}, headers=AUTH
        )

    assert offered == {
        "spec_id": SPEC,
        "window": {"start_year": 2015, "end_year": 2023, "first_year": 1978, "last_year": 2024},
    }
    assert changer.asked() == [
        {
            "spec_id": SPEC,
            "scope": {"window": {"kind": "range", "start_year": 2010, "end_year": 2024}},
        }
    ]
    created = frame_of(frames, "component.created")
    assert (created["component_id"], created["replaces"]) == ("cmp_01unit0002", "cmp_01unit0001")
    assert created["card_changes"]["window"]["start_year"] == 2010
    assert created["unit_change"]["spec_id"] == SPEC
    assert [f["step_id"] for f in frames if f["event"] == "activity.step"] == ["u1", "u2", "u3"]
    assert [b["component_id"] for b in frame_of(frames, "done")["composition"]["blocks"]] == [
        "cmp_01unit0002"
    ]
    ((card,),) = [closed["cards"] for closed in read.json()["closed_since"]]
    assert card["card_changes"] == created["card_changes"]

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    write = next(call for call in changer.calls if call["tool"] == "write_component")
    drawn_spec = write["args"]["intent"]["frame_ref"]["spec_id"]
    _assert_records_drawn(conversation, created["component_id"], drawn_spec, {"country/KEN"})
    recorded = conversation.recorded_identity(drawn_spec)
    assert recorded is not None
    assert recorded.identity["window"] == {"kind": "range", "from": 2010, "to": 2024}


def _recorded_card_titles() -> list[str]:
    """From the JSON fixtures (a card type, or a `frame_ref`) and the tests' cards."""
    kinds = {"stat_card", "line_chart", "bar_chart", "table"}
    found: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            title = node.get("title")
            title = title.get("text") if isinstance(title, dict) else title
            kind = node.get("type")
            drawn = (isinstance(kind, str) and kind in kinds) or "frame_ref" in node
            if drawn and isinstance(title, str):
                found.add(title)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in sorted(Path(__file__).parents[4].glob("*/tests/**/*.json")):
        with contextlib.suppress(ValueError):
            walk(json.loads(path.read_text()))
    return sorted(
        found
        | {
            TITLE,
            "Aid 2020 to 2024, against 2023",
            "Aid in 2024",
            "Aid to Kenya, 2018-2024",
            "Aid to Malawi by donor (3 largest of 70 in 2024)",
            "Growth since 2019",
            "The top three donors in 2019 and in 2023",
            "Aid to Kenya, 2015/16",
            "Kenya's 2023 ODA receipts",
            "Aid to Kenya compared with Uganda",
        }
    )


_RECORDED_TITLES = _recorded_card_titles()


@pytest.mark.parametrize("title", _RECORDED_TITLES)
def test_a_changed_cards_title_names_only_its_new_years(title: str) -> None:
    retitled = changed_title(
        title, change_move(title, WindowChange(kind="window", start_year=2010, end_year=2024))
    )

    assert retitled.endswith(", 2010 to 2024")
    assert set(re.findall(r"(?<!\d)\d{4}(?!\d)", retitled)) == {"2010", "2024"}
    assert len(retitled) <= 120


@pytest.mark.parametrize("title", _RECORDED_TITLES)
def test_a_changed_cards_title_names_only_its_new_places(title: str) -> None:
    change = PlacesChange(kind="places", role="destination", entities=["country/UGA"])
    retitled = changed_title(title, change_move(title, change))

    assert "Uganda" in retitled
    assert "Kenya" not in retitled
    assert len(retitled) <= 120


@pytest.mark.parametrize(
    ("title", "change", "retitled"),
    [
        (
            "Gross disbursements to Nigeria for health, 2010 to 2024",
            WindowChange(kind="window", start_year=2015, end_year=2020),
            "Gross disbursements to Nigeria for health, 2015 to 2020",
        ),
        (
            "Aid to Kenya, 2015 to 2023",
            WindowChange(kind="window", start_year=2020, end_year=2020),
            "Aid to Kenya, 2020",
        ),
        (
            "Kenya's 2023 ODA receipts",
            WindowChange(kind="window", start_year=2010, end_year=2024),
            "Gross disbursements, France to Kenya, 2010 to 2024",
        ),
        (
            "Aid to Kenya, latest year",
            PlacesChange(kind="places", role="destination", entities=["country/UGA"]),
            "Aid to Uganda, latest year",
        ),
        (
            "Health aid to Kenya, 2015 to 2020",
            PlacesChange(kind="places", role="destination", entities=["country/UGA"]),
            "Health aid to Uganda, 2015 to 2020",
        ),
        (
            "Aid to Kenya compared with Uganda",
            PlacesChange(kind="places", role="destination", entities=["country/UGA"]),
            "Gross disbursements, France to Uganda, 2015 to 2023",
        ),
        (
            "Malaria grants to Ethiopia",
            WindowChange(kind="window", start_year=2010, end_year=2024),
            "Malaria grants to Ethiopia, 2010 to 2024",
        ),
        (
            "Guatemala's GDP, 1960\u20132024",
            WindowChange(kind="window", start_year=2000, end_year=2020),
            "Guatemala's GDP, 2000 to 2020",
        ),
    ],
    ids=[
        "range",
        "one-year",
        "year-inside",
        "latest-kept-on-places",
        "subject-kept-on-places",
        "place-already-named",
        "no-period",
        "dashed-range",
    ],
)
def test_a_changed_cards_title_is_built_from_its_parts(
    title: str, change: Any, retitled: str
) -> None:
    assert changed_title(title, change_move(title, change)) == retitled


@pytest.mark.parametrize(
    ("title", "change", "retitled"),
    [
        (
            f"{'Aid ' * 24}to Kenya, without Chad and 4 others, 2023",
            WindowChange(kind="window", start_year=2010, end_year=2024),
            f"{('Aid ' * 20).strip()}, without Chad and 4 others, 2010 to 2024",
        ),
        (
            f"{'Aid ' * 14}to Kenya (excluding the World Bank Group), without Chad and 4 others, 2023",
            WindowChange(kind="window", start_year=2010, end_year=2024),
            f"{'Aid ' * 14}to Kenya, without Chad and 4 others, 2010 to 2024",
        ),
        (
            "Aid to Kenya compared with Uganda, without Chad and 4 others",
            PlacesChange(kind="places", role="destination", entities=["country/UGA"]),
            "Gross disbursements, France to Uganda, without Chad and 4 others, 2015 to 2023",
        ),
    ],
    ids=["subject-kept", "cut-in-a-bracket", "built-again"],
)
def test_a_changed_cards_title_keeps_who_its_sum_leaves_out(
    title: str, change: Any, retitled: str
) -> None:
    move = change_move(title, change)
    move = replace(move, card=replace(move.card, left_out="without Chad and 4 others"))

    assert changed_title(title, move) == retitled


def _unit_step(created: Mapping[str, Any]) -> dict[str, Any]:
    return apply_body(created["component_id"], created["unit_change"]["spec_id"], CONSTANT_2023)


def _years_step(created: Mapping[str, Any]) -> dict[str, Any]:
    return change_body(created["component_id"], created["card_changes"]["spec_id"], YEARS)


def _places_step(created: Mapping[str, Any]) -> dict[str, Any]:
    return change_body(created["component_id"], created["card_changes"]["spec_id"], UGANDA)


_STEPS = {"unit": _unit_step, "years": _years_step, "places": _places_step}


def _offers(created: Mapping[str, Any], step: str) -> bool:
    changes = created.get("card_changes") or {}
    return {
        "unit": "unit_change" in created,
        "years": "window" in changes,
        "places": any(p["role"] == "destination" for p in changes.get("places") or ()),
    }[step]


def _kept(fetched: Mapping[str, Any], step: str) -> bool:
    scope = fetched.get("scope") or {}
    return {
        "unit": fetched["spec_id"] != SPEC,
        "years": scope.get("window") == {"kind": "range", "start_year": 2010, "end_year": 2024},
        # Route 5 merges roles by key, so the provider stays as the base binds it.
        "places": (scope.get("entities") or {}).get("destination") == ["dcid:country/UGA"],
    }[step]


@pytest.mark.parametrize(
    ("first", "second"),
    [(a, b) for a in _STEPS for b in _STEPS if a != b],
)
async def test_a_second_change_keeps_the_first_and_is_offered_after_it(
    pg_engine: AsyncEngine, first: str, second: str
) -> None:
    """The state read marks each change's turn with the card it named and what changed."""
    app = _changes_app(pg_engine)
    app.state.studio.place_options = Places()
    changer = Changer()
    named = []
    async with app_client(app) as client:
        frames = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = changer
        for step in (first, second):
            created = frame_of(frames, "component.created")
            assert _offers(created, step)
            named.append(created["component_id"])
            frames = await stream_frames(client, "/api/studio/turn", _STEPS[step](created))
        read = (
            await client.get(
                "/api/studio/state",
                params={"conversation_id": CONVERSATION, "since": 0},
                headers=AUTH,
            )
        ).json()

    marks = {"unit": {"kind": "unit"}, "years": {"kind": "window"}}
    marks["places"] = {"kind": "places", "role": "destination"}
    assert [turn.get("card_change") for turn in read["closed_since"]] == [
        None,
        {"component_id": named[0], **marks[first]},
        {"component_id": named[1], **marks[second]},
    ]
    assert read["turn"]["card_change"] == {"component_id": named[1], **marks[second]}

    first_fetch, last_fetch = changer.asked()
    assert _kept(first_fetch, first)
    assert _kept(last_fetch, first)
    assert _kept(last_fetch, second)
    created = frame_of(frames, "component.created")
    assert _offers(created, first)
    assert _offers(created, second)
    assert created["card_changes"]["spec_id"] == last_fetch["spec_id"]


async def test_a_follow_up_after_card_changes_sends_jev_the_users_own_words_alone(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lines the changes wrote in the turns' records must stay out."""
    asked: list[Any] = []

    async def answer(request: httpx2.Request) -> httpx2.Response:
        asked.append(json.loads(request.content)["state"])
        return httpx2.Response(503)

    client_to_jev = httpx2.AsyncClient(transport=httpx2.MockTransport(answer))

    async def shared() -> httpx2.AsyncClient:
        return client_to_jev

    monkeypatch.setattr(jev, "_shared_client", shared)
    jev.jev_settings.set(jev.JevSettings(dfo_jev_api_key="k"))
    app = build_app(
        *first_turn(),
        text_part("It rose."),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    app.state.studio.place_options = Places()
    async with app_client(app) as client:
        frames = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = Changer()
        for step in ("years", "places", "unit"):
            created = frame_of(frames, "component.created")
            frames = await stream_frames(client, "/api/studio/turn", _STEPS[step](created))
        await stream_frames(client, "/api/studio/turn", studio_turn_body("Did it rise?"))
        await asyncio.gather(*jev._exchanges, return_exceptions=True)

    assert len(app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns) == 5
    assert asked == [
        {"user_query": "France's aid to Kenya"},
        {"user_query": "Did it rise?", "earlier_questions": ["France's aid to Kenya"]},
    ]


async def test_a_card_offers_its_places_and_a_change_swaps_one(pg_engine: AsyncEngine) -> None:
    """Places are read once, for the changed role. The other role's is sent with them."""
    app = _changes_app(pg_engine)
    places = Places()
    app.state.studio.place_options = places
    changer = Changer()
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        drawn = list(places.asked)
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )

    assert drawn == []
    assert places.asked == ["destination"]
    assert frame_of(first, "component.created")["card_changes"]["places"] == [
        {
            "role": "destination",
            "multiple": True,
            "chosen": [{"id": "country/KEN", "label": "Kenya"}],
            "max": LIMITS.line_chart_series,
            "label": RECIPIENTS["noun"],
        },
        {
            "role": "origin",
            "multiple": True,
            "chosen": [{"id": "country/FRA", "label": "France"}],
            "max": LIMITS.line_chart_series,
        },
    ]
    # Route 5 keeps the provider the base binds.
    assert places.datasets == [SPEC]
    (fetched,) = changer.asked()
    assert fetched["scope"] == {"entities": {"destination": ["dcid:country/UGA"]}}
    created = frame_of(frames, "component.created")
    assert created["replaces"] == "cmp_01unit0001"
    write = next(call for call in changer.calls if call["tool"] == "write_component")
    assert write["args"]["intent"]["title"] == "France's aid to Uganda, current US dollars"
    (destination, _) = created["card_changes"]["places"]
    assert destination["chosen"] == [{"id": "country/UGA", "label": "Uganda"}]

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    drawn_spec = write["args"]["intent"]["frame_ref"]["spec_id"]
    _assert_records_drawn(conversation, created["component_id"], drawn_spec, {"country/UGA"})
    # The reading is of Search's part for Uganda.
    assert "Kenya" not in json.dumps(conversation.turns[-1]["readings"])
    # The card keeps its spec's block and draws the copy, whose definition the turn records.
    stored = conversation.components[created["component_id"]][card_unit.CARD_UNIT_KEY]
    assert stored["spec_id"] == SPEC
    assert stored["dataset_id"] == drawn_spec
    assert stored["places"] == {"destination": ["country/UGA"], "origin": ["country/FRA"]}
    assert drawn_spec in conversation.turns[-1]["identities"]


def _assert_names_served(
    conversation: Any, component_id: str, spec_id: str, places: set[str]
) -> dict[str, Any]:
    """Nothing names the spec the card was changed from. Returns the turn's record."""
    record = conversation.turns[-1]
    assert spec_id != SPEC
    fetched = conversation.components[component_id][FETCHED_KEY]
    assert fetched == {"spec_id": spec_id}
    assert f"(get_data {json.dumps(fetched, sort_keys=True)})" in record["user"]
    assert SPEC not in record["user"]
    identity = record["identities"][spec_id]["identity"]
    assert set(identity["roles"]["recipient"]) == places
    recorded = conversation.recorded_identity(spec_id)
    assert recorded is not None
    assert recorded.identity == identity
    return record


def _assert_records_drawn(
    conversation: Any, component_id: str, spec_id: str, places: set[str]
) -> None:
    """The turn's one reading is of the part Search answered for `spec_id`."""
    record = _assert_names_served(conversation, component_id, spec_id, places)
    assert [r["spec_id"] for r in record["readings"]] == [spec_id]
    assert spec_id in record["specs"]
    assert SPEC not in json.dumps(record["readings"])


async def test_a_unit_change_after_a_change_of_places_records_the_retrieval_it_drew(
    pg_engine: AsyncEngine,
) -> None:
    """The turn records no reading of the card's spec in the new unit, since that names Kenya."""
    search = Search()
    app = build_app(
        *first_turn(),
        resolver=Answers(search=search),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    app.state.studio.place_options = Places()
    changer = Changer(search=search)
    copies = WindowCopies(definitions=search.definition)
    async with serving_apis(copies), app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        moved = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )
        frames = await stream_frames(
            client, "/api/studio/turn", _unit_step(frame_of(moved, "component.created"))
        )

    _, fetched = changer.asked()
    in_unit = fetched["spec_id"]
    assert in_unit != SPEC
    assert fetched["scope"]["entities"]["destination"] == ["dcid:country/UGA"]
    created = frame_of(frames, "component.created")
    write = [call for call in changer.calls if call["tool"] == "write_component"][-1]
    drawn_spec = write["args"]["intent"]["frame_ref"]["spec_id"]
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    _assert_records_drawn(conversation, created["component_id"], drawn_spec, {"country/UGA"})
    recorded = conversation.recorded_identity(drawn_spec)
    assert recorded is not None
    assert recorded.identity["unit"] == CONSTANT_2023
    record = conversation.turns[-1]
    assert in_unit not in json.dumps(record["readings"])
    assert in_unit not in record["user"]


async def test_a_unit_change_whose_drawn_retrieval_search_refuses_closes_its_prices_next_turn(
    pg_engine: AsyncEngine,
) -> None:
    """The ledger must close the prices of the card's spec, of the new unit's and of the retrieval.

    Otherwise a fetch would default them.
    """
    changer = Changer()
    search = _ResubmitSearch(changer, "refused")
    changer.search = search
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    app.state.studio.place_options = Places()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        moved = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )
        step = _unit_step(frame_of(moved, "component.created"))
        await stream_frames(client, "/api/studio/turn", step)

    _, drawn = changer.redrawn
    assert search.resubmitted == changer.redrawn
    _, fetched = changer.asked()
    in_unit = fetched["spec_id"]
    assert in_unit != drawn
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert "readings" not in conversation.turns[-1]
    conversation.begin_turn()
    card_spec = step["apply_unit"]["spec_id"]
    assert drawn not in (card_spec, in_unit)
    assert [
        (conversation.price_decision(spec) or {}).get("source")
        for spec in (card_spec, in_unit, drawn)
    ] == ["user"] * 3


async def test_a_change_of_places_whose_card_write_fails_ends_the_turn_once(
    pg_engine: AsyncEngine, caplog: pytest.LogCaptureFixture
) -> None:
    """Search is not asked to read the retrieval again, and nothing else is logged as a fault."""
    app, changer, search = _resubmit_app(pg_engine, "held")
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer

        async def unavailable(*_: Any, **__: Any) -> Any:
            raise DatabaseUnavailable("the canvas could not be written")

        app.state.studio.store.change_canvas = unavailable
        with caplog.at_level(logging.WARNING):
            frames = await asyncio.wait_for(
                stream_frames(
                    client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
                ),
                timeout=5,
            )

    events = [frame["event"] for frame in frames]
    assert "component.created" not in events
    assert [e for e in events if e in {"done", "error"}] == ["error"]
    assert search.resubmitted == []
    assert _second_endings(caplog) == []
    said = " ".join(
        f"{r.getMessage()} {r.exc_text or ''} {r.exc_info or ''}" for r in caplog.records
    )
    for fault in ("InvalidStateError", "never retrieved", "was destroyed but it is pending"):
        assert fault not in said


class _ResubmitSearch(Search):
    """Search's resolve, answering the resubmit of a retrieval a card
    `changer` redrew was drawn on as `answer` says. Every other identity it
    answers as `_Search` does, the years read over the card's new places
    among them, which runs before the card is redrawn.

    `refused` is a refusal as data-mcp relays one, `other` a part under
    another spec_id, `pending` a part that is not `definite`, `timeout` a
    call that timed out on the surface, `raises` a fault of any other kind,
    and `held` a call that waits until `release` is set, marking
    `cancelled` when it is cancelled first. `entered` is set once the
    resubmit arrives."""

    def __init__(self, changer: Changer, answer: str) -> None:
        super().__init__()
        self.changer = changer
        self.answer = answer
        self.resubmitted: list[str] = []
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        if arguments["spec_id"] not in self.changer.redrawn:
            return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        self.resubmitted.append(arguments["spec_id"])
        self.entered.set()
        match self.answer:
            case "refused":
                return ToolCallResult(is_error=True, structured_content=dict(_NOT_RESOLVED))
            case "timeout":
                raise ToolSurfaceUnavailableError(
                    "resolve_definition timed out after 110 s", retryable=True
                )
            case "raises":
                raise RuntimeError("the answer could not be read")
            case "held":
                try:
                    await self.release.wait()
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise
            case "other":
                arguments = {**arguments, "spec_id": "spec_" + "9" * 32}
        result = await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        if self.answer == "pending":
            answered = copy.deepcopy((result.meta or {})[SEARCH_ANSWER_META_KEY])
            answered["parts"][0]["status"] = "ambiguous"
            return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: answered})
        return result


# As data-mcp relays one (`basis_alignment.PART_IS_WHOLE`).
_NOT_RESOLVED: Mapping[str, Any] = {
    "code": "upstream_error",
    "retry_mode": "do_not_retry",
    "message": "The identity cannot be resolved: identity_not_resolvable.",
    "upstream_code": "identity_not_resolvable",
}


def _resubmit_app(
    pg_engine: AsyncEngine, answer: str, **kwargs: Any
) -> tuple[Any, Changer, _ResubmitSearch]:
    """Search answers the drawn retrieval as `answer` says."""
    changer = Changer()
    search = _ResubmitSearch(changer, answer)
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
        **kwargs,
    )
    app.state.studio.place_options = Places()
    return app, changer, search


def _second_endings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "second ending frame" in r.getMessage()]


async def test_a_card_removed_while_a_change_of_places_redraws_it_is_not_read_again(
    pg_engine: AsyncEngine, caplog: pytest.LogCaptureFixture
) -> None:
    """The swap finds no slot, so the turn ends on the stale refusal's sentence."""
    app, _, search = _resubmit_app(pg_engine, "held")
    store: StudioStore = app.state.studio.store

    class _Removing(Changer):
        async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
            if tool == "write_component":

                def without(manifest: CompositionManifest | None, _: Any) -> CompositionManifest:
                    assert manifest is not None
                    return manifest.model_copy(
                        update={"blocks": [], "revision": manifest.revision + 1}
                    )

                await store.mutate_composition(PRINCIPAL, CONVERSATION, without)
            return await super().__call__(tool=tool, args=args, **kw)

    removing = _Removing()
    search.changer = removing
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = removing
        frames = await asyncio.wait_for(
            stream_frames(client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)),
            timeout=5,
        )

    events = [frame["event"] for frame in frames]
    assert "component.created" not in events
    assert events[-1] == "done"
    assert frame_of(frames, "message.complete")["text"] == UNIT_GONE_NOTE
    assert search.resubmitted == []
    assert _second_endings(caplog) == []
    conversation = store.current(PRINCIPAL, CONVERSATION)
    assert conversation is not None
    assert len(conversation.turns) == 2
    assert "error" not in conversation.turns[-1]
    assert "readings" not in conversation.turns[-1]


@pytest.mark.parametrize("answer", ["refused", "other", "pending", "timeout", "raises"])
async def test_a_change_whose_retrieval_cannot_be_read_again_names_it_without_a_reading(
    pg_engine: AsyncEngine, caplog: pytest.LogCaptureFixture, answer: str
) -> None:
    """Refused, mismatched, indefinite, timed out or raised. The change stands with one warning."""
    app, changer, search = _resubmit_app(pg_engine, answer)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        with caplog.at_level(logging.WARNING, logger="harness.studio.edit.reads"):
            frames = await stream_frames(
                client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
            )

    (served,) = changer.redrawn
    assert search.resubmitted == [served]
    created = frame_of(frames, "component.created")
    assert created["replaces"] == "cmp_01unit0001"
    assert frames[-1]["event"] == "done"
    warned = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and r.name == "harness.studio.edit.reads"
    ]
    assert [served in r.getMessage() for r in warned] == [True]
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    record = _assert_names_served(conversation, created["component_id"], served, {"country/UGA"})
    assert "error" not in record
    assert "readings" not in record
    assert served not in (record.get("specs") or {})


async def test_a_changed_card_is_sent_before_its_retrieval_is_read_again_and_a_client_that_leaves_keeps_the_change(
    pg_engine: AsyncEngine,
) -> None:
    """The read is cancelled, and the turn closes `abandoned` when the next one opens."""
    app, changer, search = _resubmit_app(pg_engine, "held")
    studio = app.state.studio
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
    studio.recorder._executor = changer
    response = await turn_endpoint(studio)(
        TurnRequest.model_validate(change_body("cmp_01unit0001", SPEC, UGANDA)),
        authorization=AUTH["Authorization"],
    )
    frames = await leave(
        response, lambda frames: any(f["event"] == "component.created" for f in frames)
    )

    assert search.entered.is_set()
    assert not search.release.is_set()
    assert search.cancelled
    assert "done" not in [frame["event"] for frame in frames]
    (served,) = changer.redrawn
    stored = await StudioStore(pg_engine).load(PRINCIPAL, CONVERSATION)
    assert stored is not None
    assert not stored.turn.recorded
    stored.begin_turn()
    record = _assert_names_served(
        stored, frame_of(frames, "component.created")["component_id"], served, {"country/UGA"}
    )
    assert record["error"] == "abandoned"
    assert "readings" not in record


async def test_a_stop_while_a_changed_cards_retrieval_is_read_again_keeps_the_change(
    pg_engine: AsyncEngine,
) -> None:
    """The turn ends `cancelled`."""
    app, changer, search = _resubmit_app(pg_engine, "held", heartbeat_seconds=0.1)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        stream = asyncio.ensure_future(
            stream_frames(client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA))
        )
        await asyncio.wait_for(search.entered.wait(), timeout=5)
        stopped = await post_stop(client)
        frames = await asyncio.wait_for(stream, timeout=5)

    assert stopped.status_code == 204
    assert search.cancelled
    assert frame_of(frames, "error")["error"]["error"] == "cancelled"
    created = frame_of(frames, "component.created")
    (served,) = changer.redrawn
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    record = _assert_names_served(conversation, created["component_id"], served, {"country/UGA"})
    assert record["error"] == "cancelled"
    assert "readings" not in record


async def test_a_read_again_that_outlasts_its_deadline_ends_the_change_without_a_reading(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Search takes longer than `DRAWN_READ_DEADLINE_S`."""
    monkeypatch.setattr(reads_, "DRAWN_READ_DEADLINE_S", 0.05)
    app, changer, search = _resubmit_app(pg_engine, "held")
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await asyncio.wait_for(
            stream_frames(client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)),
            timeout=5,
        )

    assert search.cancelled
    assert frames[-1]["event"] == "done"
    (served,) = changer.redrawn
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    record = _assert_names_served(
        conversation, frame_of(frames, "component.created")["component_id"], served, {"country/UGA"}
    )
    assert "readings" not in record


_BLOCK = spec_block()


@pytest.mark.parametrize(
    ("served", "kept"), [(False, False), (True, True)], ids=["unit-change", "drawn-retrieval"]
)
def test_a_card_change_keeps_only_the_blocks_of_the_retrievals_it_drew(
    served: bool, kept: bool
) -> None:
    """A card with no scope keeps the new unit's block only if it can change (`CARD_UNIT_KEY`)."""
    conversation = ConversationState(conversation_id="conv-blocks")
    conversation.begin_turn()
    conversation.turn.card_change = {"component_id": "cmp_01unit0001", "kind": "unit"}
    conversation.turn.readings = [{"spec_id": SPEC, "variable": "aid"}]
    conversation.turn.specs = {SPEC: copy.deepcopy(_BLOCK)}
    if served:
        conversation.turn.identities = {SPEC: {"identity": copy.deepcopy(SERVED_IDENTITY)}}
    conversation.close_turn(final_text="The card now shows it.")

    assert (SPEC in (conversation.turns[-1].get("specs") or {})) is kept


class _Asked(Places):
    """Keeps each dataset's definition, as route 6 serves it, and the visitor of each read."""

    def __init__(self) -> None:
        super().__init__()
        self.identities: list[dict[str, Any]] = []
        self.visitors: list[str | None] = []

    async def __call__(
        self, *, dataset_id: str, role: str
    ) -> tuple[tuple[tuple[str, str], ...], bool]:
        definition = await read_dataset_definition(dataset_id)
        self.identities.append(dict(definition or {}))
        self.visitors.append(current_end_caller())
        return await super().__call__(dataset_id=dataset_id, role=role)


async def test_a_cards_places_are_read_over_the_years_and_places_it_shows(
    pg_engine: AsyncEngine,
) -> None:
    """Route 7 lists one role's places with data beside the other's and over those years."""
    visitor = "user:" + "0123456789abcdef" * 2
    app = _changes_app(pg_engine, settings=Settings(studio_api_token="test-token"))
    door = _Asked()
    app.state.studio.place_options = door
    changer = Changer()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        years = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )
        created = frame_of(years, "component.created")
        picker = await client.get(
            "/api/studio/places",
            params=_places_query(component_id=created["component_id"]),
            headers={**AUTH, CALLER_HEADER: visitor},
        )
        await stream_frames(
            client, "/api/studio/turn", change_body(created["component_id"], SPEC, UGANDA)
        )

    assert picker.status_code == 200
    window = {"kind": "range", "from": 2010, "to": 2024}
    assert [(i["window"], i["roles"]) for i in door.identities] == [
        (window, {"provider": ["country/FRA"], "recipient": ["country/KEN"]})
    ] * 2
    assert door.visitors == [visitor, None]


class _ScopedSearch(Search):
    """`Search`, whose datasets of France's aid to Uganda hold data from 1999 to 2020
    only, or, with `unknown`, state no years."""

    def __init__(self, *, unknown: bool = False) -> None:
        super().__init__()
        self.unknown = unknown

    @override
    def part_for(self, identity: Mapping[str, Any], dataset_id: str) -> dict[str, Any]:
        part = super().part_for(identity, dataset_id)
        if not any(name.get("node") == "country/UGA" for name in part["names"]):
            return part
        if self.unknown:
            part.pop("coverage", None)
        else:
            part["coverage"] = {**part["coverage"], "from": 1999, "to": 2020}
        return part


@pytest.mark.parametrize(
    ("unknown", "window"), [(False, (1999, 2023)), (True, None)], ids=["read", "unknown"]
)
async def test_after_a_change_of_places_the_years_offered_are_the_new_places(
    pg_engine: AsyncEngine, unknown: bool, window: tuple[int, int] | None
) -> None:
    """Kenya's data runs from 1978, and Uganda's from 1999 to 2020.

    The offer is widened to the years the card draws. Where Search states none, none are offered.
    """
    search = _ScopedSearch(unknown=unknown)
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    app.state.studio.place_options = Places()
    changer = Changer()
    async with serving_apis(search.search), app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )

    offered = frame_of(frames, "component.created")["card_changes"].get("window")
    assert (
        (offered["first_year"], offered["last_year"]) if offered is not None else None
    ) == window
    # Route 4 describes the copy for its years, and again as the retrieval the card drew.
    (picked,) = search.posted
    assert picked["set"]["roles"] == {"recipient": ["country/UGA"]}
    assert search.search.described() == [search.stored(picked)] * 2


@pytest.mark.parametrize(
    ("change", "kept"),
    [(YEARS, ["Kenya", "France"]), (UGANDA, ["France"])],
    ids=["years", "places"],
)
async def test_a_changed_cards_drawn_block_keeps_the_rows_that_still_name_its_places(
    pg_engine: AsyncEngine, change: dict[str, Any], kept: list[str]
) -> None:
    """The retrieval's answer has no words. The rows come from the first turn's search."""
    _, *drawn = first_turn()
    named = call_part(
        "search",
        {
            "parts": [
                {
                    "variable": "aid from France to Kenya",
                    "entities": [
                        {"text": "France", "role": "from"},
                        {"text": "Kenya", "role": "to"},
                    ],
                }
            ]
        },
    )
    app = build_app(
        named,
        *drawn,
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    app.state.studio.place_options = Places()
    changer = Changer()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        await stream_frames(client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change))

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    write = next(call for call in changer.calls if call["tool"] == "write_component")
    block = conversation.turns[-1]["specs"][write["args"]["intent"]["frame_ref"]["spec_id"]]
    assert [row["text"] for row in block.get("_bound_refs") or ()] == kept


@pytest.mark.parametrize("rows", [12, 0], ids=["fetched", "empty"])
async def test_a_change_of_places_reads_its_years_from_the_copy_it_fetched(
    pg_engine: AsyncEngine, rows: int
) -> None:
    """The change posts no second edit for the years. An empty fetch ends it."""
    search = _ScopedSearch()
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    app.state.studio.place_options = Places()
    async with serving_apis(search.search), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = Changer(rows=rows)
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 0}, headers=AUTH
        )

    (picked,) = search.posted
    assert picked["set"] == {"roles": {"recipient": ["country/UGA"]}}
    if rows:
        assert frame_of(frames, "component.created")["card_changes"]["window"]["first_year"] == 1999
        return
    assert frame_of(frames, "message.complete")["text"].startswith("The card is unchanged.")
    (card,) = read.json()["closed_since"][0]["cards"]
    assert card["component_id"] == "cmp_01unit0001"
    assert card["card_changes"] == frame_of(first, "component.created")["card_changes"]


@pytest.mark.parametrize(
    ("copied", "reused"),
    [
        ({}, True),
        ({"facets": {"unit": "USD/constant/2024/donor"}}, False),
        ({"window": {"kind": "range", "from": 2019, "to": 2019}}, False),
        ({"roles": {"recipient": ["country/RWA"]}}, False),
    ],
    ids=["spec-over-the-places", "another-facet", "another-window", "other-places"],
)
def test_only_a_copy_that_is_the_spec_over_the_cards_places_gives_its_years(
    copied: dict[str, Any], reused: bool
) -> None:
    """A copy that differs by more than its places is another dataset."""
    definition = identity_v2.made(
        family="f",
        roles={"provider": ["country/FRA"], "recipient": ["country/KEN"]},
        window={"kind": "range", "from": 2010, "to": 2024},
    )
    places = {"destination": ["country/UGA"]}
    stored = {
        **definition,
        "roles": {"provider": ["country/FRA"], "recipient": ["country/UGA"]},
        **copied,
    }
    copy = WindowedPin(spec_id="spec_" + "1" * 32, identity=stored, windowed_from=SPEC, block={})

    assert (reads_._scope_copy(copy, definition, places) is copy) is reused


# As the drawn series' coordinates name them.
_ELECTED = {
    "provenance": "provenance/OECDDAC2A",
    "measurementMethod": "GrantEquivalent",
    "unit": "CurrencyUSD",
}
# As a route 5 edit binds them, and as the read of the copy states them.
_ELECTED_BOUND = {
    "provenance": {"ref": "provenance/OECDDAC2A"},
    "measurement_method": {"ref": "GrantEquivalent"},
    "unit": {"ref": "CurrencyUSD"},
}


def _faceted(outcome: dict[str, Any], facets: Mapping[str, str]) -> dict[str, Any]:
    for series in outcome["component"]["fact_summary"]["series"]:
        series["coordinates"] = {"destination": "country/KEN", **facets}
    return outcome


class _FacetedChanger(Changer):
    def __init__(self, facets: Mapping[str, str]) -> None:
        super().__init__()
        self.facets = dict(facets)

    async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        outcome = await super().__call__(tool=tool, args=args, **kw)
        return _faceted(outcome, self.facets) if tool == "write_component" else outcome


@pytest.mark.parametrize(
    ("redrawn", "lands"),
    [(_ELECTED, True), ({**_ELECTED, "measurementMethod": "Flows"}, False)],
    ids=["same-facets", "another-method"],
)
@pytest.mark.parametrize("change", [YEARS, UGANDA], ids=["years", "places"])
async def test_a_change_keeps_the_facets_the_card_was_drawn_with(
    pg_engine: AsyncEngine,
    change: dict[str, Any],
    redrawn: dict[str, str],
    lands: bool,
) -> None:
    """The fetch binds them. A redraw counting another facet is refused."""
    first_results = first_turn_results()
    first_results[-1] = _faceted(first_results[-1], _ELECTED)
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_results),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    app.state.studio.place_options = Places()
    changer = _FacetedChanger(redrawn)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )

    (fetched,) = changer.asked()
    assert fetched["scope"]["facets"] == _ELECTED_BOUND
    created = [f for f in frames if f["event"] == "component.created"]
    assert bool(created) is lands
    if not lands:
        assert frame_of(frames, "message.complete")["text"].startswith("The card is unchanged.")
        blocks = app.state.studio.store.current(PRINCIPAL, CONVERSATION).composition.blocks
        assert [b.component_id for b in blocks] == ["cmp_01unit0001"]


async def test_a_unit_change_binds_the_source_and_method_the_card_was_drawn_with(
    pg_engine: AsyncEngine,
) -> None:
    search = Search()
    first_results = first_turn_results()
    first_results[-1] = _faceted(first_results[-1], _ELECTED)
    app = build_app(
        *first_turn(),
        resolver=Answers(search=search),
        executor=ScriptedExecutor(first_results),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = _FacetedChanger(_ELECTED)
        await stream_frames(
            client, "/api/studio/turn", apply_body("cmp_01unit0001", SPEC, CONSTANT_2023)
        )

    (posted,) = search.posted
    facets = posted["set"]["facets"]
    assert {axis: facets[axis] for axis in ("provenance", "measurementMethod")} == {
        "provenance": "provenance/OECDDAC2A",
        "measurementMethod": "GrantEquivalent",
    }
    assert posted["set"]["unit"] == CONSTANT_2023


def _places_query(
    component_id: str = "cmp_01unit0001", role: str = "destination"
) -> dict[str, str]:
    return {"conversation_id": CONVERSATION, "component_id": component_id, "role": role}


async def test_the_places_a_role_can_change_to_are_read_when_asked(pg_engine: AsyncEngine) -> None:
    app = _changes_app(pg_engine)
    places = Places()
    app.state.studio.place_options = places
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        read = await client.get("/api/studio/places", params=_places_query(), headers=AUTH)

    assert read.status_code == 200
    assert read.json() == {
        "component_id": "cmp_01unit0001",
        "role": "destination",
        "options": [
            {"id": "country/KEN", "label": "Kenya"},
            {"id": "country/UGA", "label": "Uganda"},
        ],
        "truncated": False,
    }
    assert places.asked == ["destination"]
    # The card states nothing its dataset leaves unstated, so no copy is read.
    assert places.datasets == [SPEC]


@pytest.mark.parametrize(
    ("query", "door", "answer"),
    [
        (
            {"conversation_id": "conv_other"},
            Places(),
            (404, "not_found", None, "/conversation_id"),
        ),
        (
            {"component_id": "cmp_01gone0000"},
            Places(),
            (422, "constraint_violation", "scope_choice_stale", "/component_id"),
        ),
        (
            {"role": "observationAbout"},
            Places(),
            (422, "constraint_violation", "change_not_offered", "/role"),
        ),
        (
            {},
            Places(down=True),
            (503, "transient_unavailable", "place_options_unavailable", "/role"),
        ),
        (
            {},
            Places(refuses=True),
            (422, "constraint_violation", "change_not_offered", "/role"),
        ),
        ({}, None, (503, "capability_unavailable", None, None)),
    ],
    ids=[
        "unknown-conversation",
        "card-gone",
        "role-not-offered",
        "door-down",
        "door-refuses",
        "door-off",
    ],
)
async def test_a_places_read_that_cannot_answer_is_refused(
    pg_engine: AsyncEngine,
    query: dict[str, str],
    door: Places | None,
    answer: tuple[int, str, str | None, str | None],
) -> None:
    app = _changes_app(pg_engine)
    app.state.studio.place_options = door
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        read = await client.get(
            "/api/studio/places", params={**_places_query(), **query}, headers=AUTH
        )

    body = read.json()
    assert (read.status_code, body["error"], body.get("constraint_id"), body.get("pointer")) == (
        answer
    )


@pytest.mark.parametrize(
    ("code", "told"),
    [("rate_coverage_gap", True), ("recipe_not_declared", False), ("dataset_unknown", False)],
)
async def test_places_the_engine_refuses_to_list_are_refused_in_its_words(
    pg_engine: AsyncEngine, code: str, told: bool
) -> None:
    """Another refusal's detail can name an id, so it is not shown."""
    reason = "There is no exchange rate for these figures in 2024."
    app = _changes_app(pg_engine)
    app.state.studio.place_options = Places()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.place_options = Places(
            refusal=LiveApisError(status=422, code=code, retryable=False, detail=reason)
        )
        answers = [
            await client.get("/api/studio/places", params=_places_query(), headers=AUTH),
            await client.post(
                "/api/studio/turn", json=change_body("cmp_01unit0001", SPEC, UGANDA), headers=AUTH
            ),
        ]

    assert [
        (answer.status_code, answer.json()["constraint_id"], reason in answer.json()["detail"])
        for answer in answers
    ] == [(422, "change_not_offered", told)] * 2


class _NoDoorApis:
    async def read_place_options(self, **_: Any) -> Any:
        raise LiveApisError(status=404, code=ROUTE_GROUP_ABSENT, retryable=False)


async def test_an_apis_serving_no_options_door_stops_the_cards_offering_places(
    pg_engine: AsyncEngine,
) -> None:
    """Route 7 answers `route_group_absent`. The card still offers its years."""
    app = _changes_app(pg_engine)
    app.state.studio.place_options = ApisPlaceOptions(
        base_url="http://apis.test",
        client=_NoDoorApis(),  # ty: ignore[invalid-argument-type] -- the one read the reader makes
    )
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        # The change meets the 404 first, then the places read finds the offers stopped.
        changed = await client.post(
            "/api/studio/turn", json=change_body("cmp_01unit0001", SPEC, UGANDA), headers=AUTH
        )
        reads = [
            changed,
            await client.get("/api/studio/places", params=_places_query(), headers=AUTH),
        ]
        state = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 0}, headers=AUTH
        )

    assert "places" in frame_of(first, "component.created")["card_changes"]
    assert [(r.status_code, r.json()["error"]) for r in reads] == [
        (503, "capability_unavailable"),
        (503, "capability_unavailable"),
    ]
    (card,) = state.json()["closed_since"][0]["cards"]
    assert "places" not in card["card_changes"]
    assert "window" in card["card_changes"]


@pytest.mark.parametrize(
    ("door", "answer"),
    [
        (Places(down=True), (503, "transient_unavailable", "place_options_unavailable")),
        (Places(refuses=True), (422, "constraint_violation", "change_not_offered")),
    ],
    ids=["door-down", "door-refuses"],
)
async def test_a_change_of_places_whose_door_cannot_be_read_is_refused(
    pg_engine: AsyncEngine, door: Places, answer: tuple[int, str, str]
) -> None:
    """An unread door refuses for now, and one that refuses the card's places for good."""
    app = _changes_app(pg_engine)
    app.state.studio.place_options = Places()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.place_options = door
        response = await client.post(
            "/api/studio/turn", json=change_body("cmp_01unit0001", SPEC, UGANDA), headers=AUTH
        )

    body = response.json()
    assert (
        response.status_code,
        body["error"],
        body["constraint_id"],
        body["pointer"],
    ) == (*answer, "/apply_change")
    assert len(app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns) == 1


async def test_a_card_offers_no_places_with_the_door_off(pg_engine: AsyncEngine) -> None:
    """The deployment's setting turns the door off."""
    app = _changes_app(pg_engine)
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        response = await client.post(
            "/api/studio/turn", json=change_body("cmp_01unit0001", SPEC, UGANDA), headers=AUTH
        )

    assert "places" not in frame_of(first, "component.created")["card_changes"]
    assert (response.status_code, response.json()["error"]) == (503, "capability_unavailable")
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert len(conversation.turns) == 1
    assert [b.component_id for b in conversation.composition.blocks] == ["cmp_01unit0001"]


@pytest.mark.parametrize(
    ("entities", "read"),
    [
        (["country/TZA"], ["destination"]),
        (["country/KEN"], []),
        ([f"country/C{n}" for n in range(LIMITS.line_chart_series + 1)], []),
    ],
    ids=["unlisted", "the-place-it-shows", "more-than-the-chart-draws"],
)
async def test_a_change_of_places_outside_the_offer_is_refused(
    pg_engine: AsyncEngine, entities: list[str], read: list[str]
) -> None:
    """The places the card shows, and more than its chart draws, are refused before any read."""
    app = _changes_app(pg_engine)
    places = Places()
    app.state.studio.place_options = places
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        response = await client.post(
            "/api/studio/turn",
            json=change_body("cmp_01unit0001", SPEC, {**UGANDA, "entities": entities}),
            headers=AUTH,
        )

    assert response.status_code == 422
    assert (response.json()["constraint_id"], response.json()["pointer"]) == (
        "change_not_offered",
        "/apply_change",
    )
    assert places.asked == read
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert len(conversation.turns) == 1
    assert [b.component_id for b in conversation.composition.blocks] == ["cmp_01unit0001"]


@pytest.mark.parametrize(
    ("component_id", "spec_id", "change", "constraint"),
    [
        ("cmp_01gone0000", SPEC, YEARS, "scope_choice_stale"),
        ("cmp_01unit0001", "spec_" + "f" * 32, YEARS, "scope_choice_stale"),
        (
            "cmp_01unit0001",
            SPEC,
            {"kind": "window", "start_year": 1950, "end_year": 2024},
            "change_not_offered",
        ),
        (
            "cmp_01unit0001",
            SPEC,
            {"kind": "window", "start_year": 2015, "end_year": 2023},
            "change_not_offered",
        ),
    ],
    ids=[
        "card-gone",
        "other-spec",
        "years-outside",
        "years-it-shows",
    ],
)
async def test_a_change_that_cannot_apply_is_refused_before_the_stream_and_the_card_stays(
    pg_engine: AsyncEngine,
    component_id: str,
    spec_id: str,
    change: dict[str, Any],
    constraint: str,
) -> None:
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results(), strict=True),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- never called here
        engine=pg_engine,
    )
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        response = await client.post(
            "/api/studio/turn", json=change_body(component_id, spec_id, change), headers=AUTH
        )

    assert response.status_code == 422
    body = response.json()
    assert (body["constraint_id"], body["pointer"]) == (constraint, "/apply_change")
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert len(conversation.turns) == 1
    assert [b.component_id for b in conversation.composition.blocks] == ["cmp_01unit0001"]


@pytest.mark.parametrize("change", [YEARS, UGANDA], ids=["years", "places"])
async def test_a_change_whose_data_comes_back_empty_leaves_the_card_and_its_offers(
    pg_engine: AsyncEngine, change: dict[str, Any]
) -> None:
    """Search lists a place it cannot count coverage for."""
    app = _changes_app(pg_engine)
    app.state.studio.place_options = Places()
    changer = Changer(rows=0)
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 0}, headers=AUTH
        )

    assert "component.created" not in [f["event"] for f in frames]
    assert "write_component" not in [call["tool"] for call in changer.calls]
    failed = [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    assert [f["step_id"] for f in failed] == ["u2"]
    assert frame_of(frames, "message.complete")["text"].startswith("The card is unchanged.")
    first_card = frame_of(first, "component.created")
    (card,) = read.json()["closed_since"][0]["cards"]
    assert card["component_id"] == "cmp_01unit0001"
    assert card["card_changes"] == first_card["card_changes"]
    assert card["unit_change"] == first_card["unit_change"]


@pytest.mark.parametrize(
    ("change", "meta", "rewritten"),
    [
        (
            YEARS,
            {
                "subtitle": "Gross disbursements, 2015 to 2023",
                "description": "Aid has grown since 2015.",
                "x_label": "Year",
                "y_label": "USD, current prices",
            },
            {"x_label": "Year", "y_label": "USD, current prices"},
        ),
        (
            UGANDA,
            {
                "subtitle": "What Kenya receives from France",
                "description": "Kenya's receipts set beside Kenya's needs.",
                "x_label": "Kenya",
                "y_label": "USD, current prices",
            },
            {"y_label": "USD, current prices"},
        ),
    ],
    ids=["years", "places"],
)
async def test_a_change_of_years_or_places_drops_the_card_meta_that_may_name_the_old_ones(
    pg_engine: AsyncEngine,
    change: dict[str, Any],
    meta: dict[str, str],
    rewritten: dict[str, str],
) -> None:
    """An axis label is kept only when it names no year and no place the card showed."""
    app = _two_cards_app(pg_engine)
    app.state.studio.place_options = Places()
    changer = Changer()
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        arranged = await client.post(
            "/api/studio/composition",
            json=mutation_body(
                frame_of(first, "done")["composition"],
                [
                    {"op": "set_card_meta", "component_id": "cmp_01unit0001", "meta": meta},
                    {
                        "op": "set_layout_hints",
                        "layout_hints": [
                            {"type": "comparison", "members": ["cmp_01unit0001", "cmp_01unit0009"]}
                        ],
                    },
                ],
            ),
            headers=AUTH,
        )
        assert arranged.status_code == 200
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 1}, headers=AUTH
        )

    after = frame_of(frames, "done")["composition"]
    new, _ = after["blocks"]
    assert (new["component_id"], new["meta"]) == ("cmp_01unit0002", rewritten)
    assert after["layout_hints"] == [
        {"type": "comparison", "members": ["cmp_01unit0002", "cmp_01unit0009"]}
    ]
    ((card,),) = [closed["cards"] for closed in read.json()["closed_since"]]
    assert card["fact_summary"] == frame_of(frames, "component.created")["fact_summary"]
    if change is YEARS:
        assert card["fact_summary"]["window"] == {"start": "2010", "end": "2024"}


def _one_year_app(
    pg_engine: AsyncEngine,
    year: int,
    *,
    type_: str = "stat_card",
    part: Mapping[str, Any] | None = None,
) -> Any:
    """`part` is what its search is answered with."""
    return build_app(
        search_call("aid from France to Kenya"),
        fetch_call(SPEC, stat_vars="sum"),
        make_charts_call(chart(frame_id_for(REF), type_=type_, title=TITLE)),
        text_part("Here is the card."),
        resolver=Answers(answer(part)),
        executor=ScriptedExecutor(
            [
                {"outcome": "ok", "frame_refs": [REF], "summary": "fetched"},
                VIEW,
                written_component("cmp_01unit0001", REF, f"Aid to Kenya, {year}", (year, year)),
            ]
        ),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a unit change reads
        engine=pg_engine,
    )


@pytest.mark.parametrize("latest", [False, True], ids=["one-year", "asked-for-the-latest-year"])
async def test_a_card_showing_one_year_moves_to_another_year(
    pg_engine: AsyncEngine, latest: bool
) -> None:
    """A card asked for its latest year drops that window, or it would show that year again."""
    app = _one_year_app(pg_engine, 2023)
    changer = Changer()
    changer.title = "Aid to Kenya, 2023"
    changer.type = "stat_card"
    if latest:
        latest_window = {
            "start": {"anchor": "latest", "offset": 0},
            "end": {"anchor": "latest", "offset": 0},
        }
        described = changer.__call__

        async def answer(*, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
            result = await described(tool=tool, args=args, **kw)
            if tool == "describe_component":
                result["component_body"]["stored_intent"]["window"] = latest_window
            return result

        executor: Any = answer
    else:
        executor = changer
    one_year = {"kind": "window", "start_year": 2020, "end_year": 2020}
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = executor
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, one_year)
        )

    assert frame_of(first, "component.created")["card_changes"]["window"] == {
        "start_year": 2023,
        "end_year": 2023,
        "first_year": 1978,
        "last_year": 2024,
        "single": True,
    }
    (fetched,) = changer.asked()
    assert fetched["scope"] == {"window": {"kind": "range", "start_year": 2020, "end_year": 2020}}
    write = next(call for call in changer.calls if call["tool"] == "write_component")
    assert "window" not in write["args"]["intent"]
    assert write["args"]["intent"]["title"] == "Aid to Kenya, 2020"
    window = frame_of(frames, "component.created")["card_changes"]["window"]
    assert (window["start_year"], window["end_year"]) == (2020, 2020)


async def test_a_line_of_one_year_moves_to_a_span_as_a_line(pg_engine: AsyncEngine) -> None:
    """The card keeps its current dollars. Constant prices are one unit change away."""
    part = spec_part()
    part["coverage"] |= {"from": 2023, "to": 2023, "rows": 1}
    app = _one_year_app(pg_engine, 2023, type_=TYPE, part=with_years_held(part, 1978, 2024, [1990]))
    changer = Changer()
    changer.title = "Aid to Kenya, 2023"
    span = {"kind": "window", "start_year": 2015, "end_year": 2022}
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, span)
        )
        widened = frame_of(frames, "component.created")
        repriced = await stream_frames(client, "/api/studio/turn", _unit_step(widened))

    assert frame_of(first, "component.created")["card_changes"]["window"] == {
        "start_year": 2023,
        "end_year": 2023,
        "first_year": 1978,
        "last_year": 2024,
        "missing_years": [1990],
    }
    fetched, fetched_constant = changer.asked()
    assert fetched["scope"] == {"window": {"kind": "range", "start_year": 2015, "end_year": 2022}}
    write = next(call for call in changer.calls if call["tool"] == "write_component")
    assert write["args"]["intent"]["type"] == "line_chart"
    window = widened["card_changes"]["window"]
    assert (window["start_year"], window["end_year"]) == (2015, 2022)
    assert widened["unit_change"]["offer"]["start"] == _CURRENT
    assert fetched_constant["scope"]["window"] == fetched["scope"]["window"]
    assert frame_of(repriced, "component.created")["unit_change"]["offer"]["start"] == CONSTANT_2023


@pytest.mark.parametrize("rows", [12, 0], ids=["held", "no-figures"])
async def test_a_card_showing_one_year_changes_place_at_that_year(
    pg_engine: AsyncEngine, rows: int
) -> None:
    """Uganda is fetched at 2023 alone, the year the title keeps."""
    app = _one_year_app(pg_engine, 2023)
    door = _Asked()
    app.state.studio.place_options = door
    changer = Changer(rows=rows)
    changer.title = "Aid to Kenya, 2023"
    changer.type = "stat_card"
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = changer
        picker = await client.get(
            "/api/studio/places", params=_places_query(component_id="cmp_01unit0001"), headers=AUTH
        )
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 0}, headers=AUTH
        )

    shown = frame_of(first, "component.created")["card_changes"]["window"]["start_year"]
    (fetched,) = changer.asked()
    window = {"kind": "range", "start_year": shown, "end_year": shown}
    assert fetched["scope"]["window"] == window
    assert picker.status_code == 200
    assert [i.get("window") for i in door.identities] == [
        {"kind": "range", "from": shown, "to": shown}
    ] * 2
    if rows:
        created = frame_of(frames, "component.created")
        assert created["card_changes"]["window"]["start_year"] == shown
        assert created["payload"]["component"]["title"]["text"].endswith(str(shown))
        return
    assert "write_component" not in [call["tool"] for call in changer.calls]
    assert frame_of(frames, "message.complete")["text"].startswith("The card is unchanged.")
    (card,) = read.json()["closed_since"][0]["cards"]
    assert card["card_changes"] == frame_of(first, "component.created")["card_changes"]


async def test_a_card_showing_one_value_refuses_a_range_and_one_place_too_many(
    pg_engine: AsyncEngine,
) -> None:
    """A key number shows one value."""
    app = _one_year_app(pg_engine, 2023)
    app.state.studio.place_options = Places()
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        refused = [
            await client.post(
                "/api/studio/turn", json=change_body("cmp_01unit0001", SPEC, change), headers=AUTH
            )
            for change in (
                {"kind": "window", "start_year": 2010, "end_year": 2020},
                {**UGANDA, "entities": ["country/UGA", "country/KEN"]},
            )
        ]

    offered = frame_of(first, "component.created")["card_changes"]
    assert offered["window"]["single"] is True
    assert {p["role"]: p["multiple"] for p in offered["places"]} == {
        "destination": False,
        "origin": False,
    }
    assert [(r.status_code, r.json()["constraint_id"]) for r in refused] == [
        (422, "change_not_offered"),
        (422, "change_not_offered"),
    ]


async def test_a_chart_cut_to_one_place_can_add_places_back(pg_engine: AsyncEngine) -> None:
    """Whether a role takes several places is fixed when the chart is drawn (`multiple`)."""
    app = _changes_app(pg_engine)
    app.state.studio.place_options = Places()
    changer = Changer()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        cut = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )
        created = frame_of(cut, "component.created")
        both = {**UGANDA, "entities": ["country/UGA", "country/KEN"]}
        added = await stream_frames(
            client,
            "/api/studio/turn",
            change_body(created["component_id"], created["card_changes"]["spec_id"], both),
        )

    (destination, _) = created["card_changes"]["places"]
    assert destination["multiple"] is True
    (_, fetched) = changer.asked()
    assert fetched["scope"]["entities"]["destination"] == ["dcid:country/UGA", "dcid:country/KEN"]
    (destination, _) = frame_of(added, "component.created")["card_changes"]["places"]
    assert [o["label"] for o in destination["chosen"]] == ["Uganda", "Kenya"]


@pytest.mark.parametrize(
    ("select", "entities", "reselected"),
    [
        (
            {"destination": ["dcid:country/KEN", "dcid:country/UGA"]},
            ["country/KEN", "country/UGA", "country/TZA"],
            {"destination": ["dcid:country/KEN", "dcid:country/UGA", "dcid:country/TZA"]},
        ),
        (
            {"destination": ["dcid:country/KEN", "dcid:country/UGA"]},
            ["country/UGA"],
            {"destination": ["dcid:country/UGA"]},
        ),
        ({"destination": "country/KEN"}, ["country/UGA"], {"destination": "country/UGA"}),
        ({"stat_var": "dcid:Aid"}, ["country/UGA"], {"stat_var": "dcid:Aid"}),
        (
            {"destination": "dcid:country/KEN", "origin": "dcid:country/KEN"},
            ["country/UGA"],
            {"destination": "dcid:country/UGA", "origin": "dcid:country/KEN"},
        ),
    ],
    ids=["add-a-place", "remove-a-place", "swap-one", "other-entry", "other-role-same-place"],
)
def test_a_change_of_places_names_the_new_places_in_the_select(
    select: dict[str, Any], entities: list[str], reselected: dict[str, Any]
) -> None:
    change = PlacesChange(kind="places", role="destination", entities=entities)
    move = change_move("Aid to Kenya", change)
    move = replace(
        move,
        offer=move.offer.model_copy(
            update={
                "places": [
                    PlacesOffer(
                        role="destination",
                        multiple=True,
                        chosen=[
                            PlaceOption(id="country/KEN", label="Kenya"),
                            PlaceOption(id="country/UGA", label="Uganda"),
                        ],
                    )
                ]
            }
        ),
    )
    stored = {"type": "line_chart", "title": "Aid", "select": select}

    intent, _ = redrawn_intent(stored, {"spec_id": "s", "content_version": "c"}, move)

    assert intent["select"] == reselected


async def test_the_next_turns_model_reads_the_scope_a_changed_card_shows(
    pg_engine: AsyncEngine,
) -> None:
    """The canvas the model recalls names the card's old spec nowhere."""
    app = _changes_app(pg_engine)
    app.state.studio.place_options = Places()
    changer = Changer()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )

    (served,) = changer.redrawn
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    new_id = frame_of(frames, "component.created")["component_id"]
    said = json.dumps({"spec_id": served}, sort_keys=True)
    assert said in conversation.turns[-1]["user"]
    recalled = conversation.recall_part(part="canvas", component_id=new_id)
    model_facing = json.dumps(recalled)
    assert said in json.dumps(recalled, sort_keys=True)
    assert SPEC not in model_facing
    assert "Uganda" in model_facing


class _Recreate:
    async def __call__(self, **_: Any) -> dict[str, Any]:
        return {
            "text": "Made it a table.",
            "patch": None,
            "recreate": {
                "type": "table",
                "title": "Aid to Uganda",
                "select": {"stat_var": "dcid:Aid"},
            },
        }


async def test_an_edit_card_rebuild_keeps_the_places_a_change_set(pg_engine: AsyncEngine) -> None:
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
        edit_model=_Recreate(),
    )
    app.state.studio.place_options = Places()
    changer = Changer()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )
        changed = frame_of(frames, "component.created")
        write = next(c for c in changer.calls if c["tool"] == "write_component")
        frame_ref = write["args"]["intent"]["frame_ref"]

        async def edit(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
            if tool == "describe_component":
                return described_component(changed["component_id"], frame_ref, "Aid to Uganda")
            if tool == "write_component":
                return written_component("cmp_01unit0009", frame_ref, args["intent"]["title"])
            return VIEW if tool == "describe_frame" else {"outcome": "ok", "frame_refs": []}

        app.state.studio.recorder._executor = edit
        body = studio_turn_body("make it a table")
        body["component_ref"] = {
            "component_id": changed["component_id"],
            "revision": 1,
            "intent": "edit",
        }
        rebuilt = await stream_frames(client, "/api/studio/turn", body)

    created = frame_of(rebuilt, "component.created")
    assert created["replaces"] == changed["component_id"]
    places = {p["role"]: p for p in created["card_changes"]["places"]}
    assert places["destination"]["chosen"] == [{"id": "country/UGA", "label": "Uganda"}]
    assert places["destination"]["multiple"] is True


class _ToUganda:
    async def __call__(self, **_: Any) -> dict[str, Any]:
        select = {"stat_var": "dcid:Aid", "financingRecipient": ["country/UGA"]}
        return {"text": "Uganda alone.", "patch": {"select": select}, "recreate": None}


async def test_an_edit_card_revise_offers_the_places_the_revised_card_draws(
    pg_engine: AsyncEngine,
) -> None:
    """A change back is applied, and a change to Uganda alone is refused."""
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
        edit_model=_ToUganda(),
    )
    app.state.studio.place_options = Places()
    changer = Changer()
    both = {**UGANDA, "entities": ["country/KEN", "country/UGA"]}
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, both)
        )
        changed = frame_of(frames, "component.created")
        drawn = {p["role"]: p for p in changed["card_changes"]["places"]}["destination"]
        assert [o["id"] for o in drawn["chosen"]] == both["entities"]
        write = next(c for c in changer.calls if c["tool"] == "write_component")
        frame_ref = write["args"]["intent"]["frame_ref"]

        async def edit(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
            if tool == "describe_component":
                return described_component(
                    changed["component_id"], frame_ref, "Aid to Kenya and Uganda"
                )
            if tool == "write_component":
                revised = written_component(changed["component_id"], frame_ref, "Aid to Uganda")
                revised["component"]["revision"] = 2
                revised["component"]["payload"]["revision"] = 2
                revised["component"]["fact_summary"]["revision"] = 2
                return revised
            return (
                view_with("financingRecipient", "country/UGA")
                if tool == "describe_frame"
                else {"outcome": "ok", "frame_refs": []}
            )

        app.state.studio.recorder._executor = edit
        body = studio_turn_body("only Uganda")
        body["component_ref"] = {
            "component_id": changed["component_id"],
            "revision": 1,
            "intent": "edit",
        }
        revised = await stream_frames(client, "/api/studio/turn", body)
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 0}, headers=AUTH
        )
        app.state.studio.recorder._executor = changer
        same = await client.post(
            "/api/studio/turn",
            json=change_body(changed["component_id"], SPEC, UGANDA),
            headers=AUTH,
        )
        back = await stream_frames(
            client, "/api/studio/turn", change_body(changed["component_id"], SPEC, both)
        )

    assert frame_of(revised, "component.revised")["revision"] == 2
    cards = {c["component_id"]: c for t in read.json()["closed_since"] for c in t["cards"]}
    offered = {p["role"]: p for p in cards[changed["component_id"]]["card_changes"]["places"]}
    assert [o["id"] for o in offered["destination"]["chosen"]] == ["country/UGA"]
    assert (
        frame_of(revised, "component.revised")["card_changes"]
        == (cards[changed["component_id"]]["card_changes"])
    )
    assert (same.status_code, same.json()["constraint_id"]) == (422, "change_not_offered")
    assert frame_of(back, "component.created")["replaces"] == changed["component_id"]


async def test_a_bar_chart_over_time_keeps_one_place(pg_engine: AsyncEngine) -> None:
    """A second place would turn its periods into one bar per place at one period."""
    app = build_app(
        search_call("aid from France to Kenya"),
        fetch_call(SPEC, stat_vars="sum"),
        make_charts_call(
            chart(
                frame_id_for(REF),
                type_="bar_chart",
                title=TITLE,
                select={"stat_var": "dcid:Aid", "destination": "dcid:country/KEN"},
            )
        ),
        text_part("Here is the card."),
        resolver=Answers(),
        executor=ScriptedExecutor(
            [
                {"outcome": "ok", "frame_refs": [REF], "summary": "fetched"},
                {
                    "outcome": "ok",
                    "frame_refs": [],
                    "view": {
                        "dimensions": [
                            {"name": "stat_var", "values": ["dcid:Aid"], "plural": False},
                            {"name": "destination", "values": ["country/KEN"], "plural": False},
                        ]
                    },
                },
                written_component("cmp_01unit0001", REF, TITLE),
            ]
        ),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    app.state.studio.place_options = Places()
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        both = {**UGANDA, "entities": ["country/UGA", "country/KEN"]}
        refused = await client.post(
            "/api/studio/turn", json=change_body("cmp_01unit0001", SPEC, both), headers=AUTH
        )

    places = frame_of(first, "component.created")["card_changes"]["places"]
    assert {p["role"]: p["multiple"] for p in places} == {"destination": False, "origin": False}
    assert (refused.status_code, refused.json()["constraint_id"]) == (422, "change_not_offered")


# The model named the places as spoken. The fetch read route 5's copy with Togo's ref on the
# recipient role and with `facets`, and the card draws that copy's frame.
def _togo_ref(facets: Mapping[str, str] | None = None) -> dict[str, str]:
    edit_set: dict[str, Any] = {
        "roles": {"recipient": ["country/TGO"], "provider": ["country/FRA"]}
    }
    if facets is not None:
        edit_set["facets"] = dict(facets)
    copied = stored_id({"base": SPEC, "set": edit_set})
    return {"spec_id": copied, "content_version": "cv_" + "7" * 32}


_TOGO_REF = _togo_ref()


def _togo_app(
    pg_engine: AsyncEngine,
    labels: Mapping[str, str] | None = None,
    title: str = "Aid to Togo",
    facets: Mapping[str, str] | None = None,
) -> Any:
    edit_set: dict[str, Any] = {
        "roles": {"recipient": ["country/TGO"], "provider": ["country/FRA"]}
    }
    if facets is not None:
        edit_set["facets"] = dict(facets)
    ref = _togo_ref(facets)
    return build_app(
        search_call("aid from France to Togo"),
        fetch_call(SPEC, stat_vars="sum", edit={"set": edit_set}),
        make_charts_call(chart(frame_id_for(ref), type_=TYPE, title="Aid to Togo")),
        text_part("Here is the card."),
        resolver=Answers(),
        executor=ScriptedExecutor(
            [
                {"outcome": "ok", "frame_refs": [ref], "summary": "fetched"},
                VIEW,
                written_component(
                    "cmp_01unit0001",
                    ref,
                    title,
                    entity_labels={"country/TGO": "Togo"} if labels is None else labels,
                ),
            ]
        ),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )


async def test_a_card_fetched_by_spoken_names_offers_the_blocks_roles_and_refs(
    pg_engine: AsyncEngine,
) -> None:
    """The card draws the copy, so it reads the roles and refs the copy's block states."""
    app = _togo_app(pg_engine)
    places = Places()
    app.state.studio.place_options = places
    changer = Changer()
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Togo")
        )
        read = await client.get(
            "/api/studio/places", params=_places_query(role="destination"), headers=AUTH
        )
        app.state.studio.recorder._executor = changer
        germany = {"kind": "places", "role": "origin", "entities": ["country/DEU"]}
        await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", _TOGO_REF["spec_id"], germany)
        )

    offered = frame_of(first, "component.created")["card_changes"]
    assert offered["spec_id"] == _TOGO_REF["spec_id"]
    chosen = {p["role"]: [(o["id"], o["label"]) for o in p["chosen"]] for p in offered["places"]}
    assert chosen == {
        "destination": [("country/TGO", "Togo")],
        "origin": [("country/FRA", "France")],
    }
    assert (read.status_code, places.asked[0]) == (200, "destination")
    (fetched,) = changer.asked()
    assert fetched["scope"]["entities"] == {
        "destination": ["dcid:country/TGO"],
        "origin": ["dcid:country/DEU"],
    }


async def test_a_change_of_a_card_fetched_with_a_facet_reads_the_same_source(
    pg_engine: AsyncEngine, _window_copies: WindowCopies
) -> None:
    """The copy's definition binds the facet, though the card's series name none."""
    source = {"provenance": "OECD_DAC2A"}
    app = _togo_app(pg_engine, facets=source)
    app.state.studio.place_options = Places()
    changer = Changer()
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Togo")
        )
        app.state.studio.recorder._executor = changer
        offered = frame_of(first, "component.created")["card_changes"]
        germany = {"kind": "places", "role": "origin", "entities": ["country/DEU"]}
        changed = await stream_frames(
            client,
            "/api/studio/turn",
            change_body("cmp_01unit0001", offered["spec_id"], germany),
        )

    assert offered["spec_id"] == _togo_ref(source)["spec_id"]
    assert frame_of(changed, "component.created")["replaces"] == "cmp_01unit0001"
    (fetched,) = [call["args"]["spec_id"] for call in changer.calls if call["tool"] == "get_data"]
    definition = _window_copies._held(fetched)
    assert definition["facets"] == source
    assert definition["roles"]["provider"] == ["country/DEU"]


def test_a_changed_cards_unit_words_keep_their_base_year() -> None:
    """The year in "constant 2023 US dollars" is no period."""
    move = change_move("x", WindowChange(kind="window", start_year=2010, end_year=2024))
    move = replace(move, block=spec_block(CONSTANT_2023))

    title = changed_title("Aid to Kenya in constant 2023 US dollars, 2015 to 2023", move)
    _, rewrite = redrawn_intent({"type": "line_chart", "title": "t"}, REF, move)

    assert title == "Aid to Kenya in constant 2023 US dollars, 2010 to 2024"
    assert rewrite("y_label", "Constant 2023 USD") == "Constant 2023 USD"
    assert rewrite("x_label", "2015 to 2023") is None


@pytest.mark.parametrize("count", [1, 3, 10, 50])
def test_a_composed_title_keeps_its_period_whole_and_counts_the_places_it_cannot_list(
    count: int,
) -> None:
    """The title closes on "and N others" and ends on the whole period."""
    names = [f"Republic of Placename Number {n}" for n in range(count)]
    refs = [f"country/P{n:02d}" for n in range(count)]
    card = UnitCard(
        spec_id=SPEC,
        args={},
        places={"donor": list(refs)},
        labels=dict(zip(refs, names, strict=True)),
    )

    title = _composed_title(spec_block(), card, "2015 to 2023")

    assert len(title) <= 120
    assert title.endswith(", 2015 to 2023")
    listed = [name for name in names if re.search(rf"{name}(?!\d)", title)]
    rest = count - len(listed)
    if rest:
        assert title.endswith(f" and {rest} other{'s' if rest > 1 else ''}, 2015 to 2023")


_CUT_RECORD = CardRecord(
    title=CutTitle(
        subject="Aid to Kenya",
        clause=", 2015 to 2023",
        cut=Cut(drawn=8, ranking=Ranking.LARGEST_OF_EITHER_SIGN, holding=36, period="2023"),
    ),
)


class _Retitle:
    async def __call__(self, **_: Any) -> dict[str, Any]:
        return {"text": "Retitled.", "patch": {"title": "Aid to Kenya"}, "recreate": None}


@pytest.mark.parametrize("edit", ["retitle", "recreate"])
@pytest.mark.parametrize(
    ("converted", "unencoded"),
    [(True, False), (False, False), (True, True)],
    ids=["converted", "unconverted", "converted-unencoded"],
)
async def test_a_card_cut_to_its_largest_members_offers_no_years_or_places(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    converted: bool,
    unencoded: bool,
    edit: str,
) -> None:
    """Other years or places would draw its members under a ranking they do not have.

    A card stored before encodings were kept has no mark, so it offers none either.
    """
    monkeypatch.setattr(
        "harness.studio.translate.translator.card_records",
        lambda state: {"cmp_01unit0001": _CUT_RECORD},
    )
    if unencoded:
        # The first turn writes the card as a writer that kept no encoding did.
        monkeypatch.setattr(
            "harness.studio.translate.translator.encoded", lambda card, *_, **__: card
        )
    app = build_app(
        *first_turn(),
        resolver=Answers(answer(spec_part(converts=converted))),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
        edit_model=_Retitle() if edit == "retitle" else _Recreate(),
    )
    app.state.studio.place_options = Places()
    edited_id = "cmp_01unit0001" if edit == "retitle" else "cmp_01unit0009"

    async def edit_tools(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        if tool == "describe_component":
            return described_component("cmp_01unit0001", REF, TITLE)
        if tool == "write_component":
            written = written_component(edited_id, REF, str(args["intent"].get("title") or TITLE))
            if edit == "retitle":
                written["component"]["revision"] = 2
                written["component"]["payload"]["revision"] = 2
                written["component"]["fact_summary"]["revision"] = 2
            return written
        return VIEW if tool == "describe_frame" else {"outcome": "ok", "frame_refs": []}

    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        refused = [
            await client.post(
                "/api/studio/turn", json=change_body("cmp_01unit0001", SPEC, change), headers=AUTH
            )
            for change in (YEARS, UGANDA)
        ]
        written = copy.deepcopy(app.state.studio.store.current(PRINCIPAL, CONVERSATION).components)
        app.state.studio.recorder._executor = edit_tools
        body = studio_turn_body("retitle it" if edit == "retitle" else "make it a table")
        body["component_ref"] = {"component_id": "cmp_01unit0001", "revision": 1, "intent": "edit"}
        edited = await stream_frames(client, "/api/studio/turn", body)
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 0}, headers=AUTH
        )

    assert "card_changes" not in frame_of(first, "component.created")
    assert [(r.status_code, r.json()["constraint_id"]) for r in refused] == [
        (422, "change_not_offered")
    ] * 2
    assert written["cmp_01unit0001"]["unit_card"].get("cut", False) is not unencoded
    frame = frame_of(edited, "component.revised" if edit == "retitle" else "component.created")
    assert frame["component_id"] == edited_id
    assert frame.get("card_changes") is None
    cards = {c["component_id"]: c for t in read.json()["closed_since"] for c in t["cards"]}
    assert cards[edited_id].get("card_changes") is None
    assert (cards[edited_id].get("unit_change") is not None) is converted
    stored = app.state.studio.store.current(PRINCIPAL, CONVERSATION).components[edited_id]
    assert stored["unit_card"].get("cut", False) is not unencoded
    assert ("roles" in stored["unit_card"]) is not unencoded
    assert card_record(written["cmp_01unit0001"]) == card_record(stored) == _CUT_RECORD


def _places_only() -> tuple[ConversationState, dict[str, Any], CardLineage]:
    """Its spec converts into no other unit and states no years."""
    block = copy.deepcopy(spec_block(converts=False))
    del block[ANSWER_ENTRY_KEY]["coverage"]
    written = written_component("cmp_1", REF, TITLE)
    component, lineage = written["component"], written[CARD_LINEAGE_KEY]
    component["fact_summary"].pop("window", None)
    conversation = ConversationState(conversation_id="c1")
    conversation.turn.specs = {SPEC: block}
    blocks = card_unit.ConversationBlocks(conversation.turn.specs, conversation.turns)
    drawn = card_unit.unit_card(component, lineage, blocks)
    assert drawn is not None
    card = card_unit.encoded(
        drawn,
        block,
        intent=described_component("cmp_1", REF, TITLE)["component_body"]["stored_intent"],
        component=component,
    )
    conversation.components["cmp_1"] = {
        card_unit.CARD_UNIT_KEY: card.as_json(),
        "fact_summary": component["fact_summary"],
    }
    return conversation, component, lineage


@pytest.mark.parametrize("places", [True, False], ids=["places-on", "places-cooling-down"])
def test_a_revise_keeps_a_places_only_card_whether_or_not_places_answers(places: bool) -> None:
    """The picker returns, with what earlier changes set, once the door opens again."""
    conversation, component, lineage = _places_only()
    intent = described_component("cmp_1", REF, "Aid to Kenya")["component_body"]["stored_intent"]

    revised = decide.revised_card(conversation, "cmp_1", component, lineage, intent, places=places)

    assert revised.card is not None
    assert (revised.changes is not None) is places
    entry = {**conversation.components["cmp_1"], card_unit.CARD_UNIT_KEY: revised.card}
    later = changes_.stored_card_changes(
        entry, conversation.turn.specs, conversation.turns, places=True
    )
    assert later is not None and [p.role for p in later.places or ()]


@pytest.mark.parametrize("encoded", [True, False], ids=["encoded", "unencoded"])
def test_a_stored_card_offers_years_and_places_only_with_its_encoding(encoded: bool) -> None:
    """A change cannot be checked against what such a card draws."""
    written = written_component("cmp_1", REF, TITLE)
    component, lineage = written["component"], written[CARD_LINEAGE_KEY]
    block = spec_block()
    specs = {SPEC: block}
    card = card_unit.unit_card(component, lineage, card_unit.ConversationBlocks(specs, []))
    assert card is not None and card.roles is None
    if encoded:
        intent = described_component("cmp_1", REF, TITLE)["component_body"]["stored_intent"]
        card = card_unit.encoded(card, block, intent=intent, component=component)
    entry = {card_unit.CARD_UNIT_KEY: card.as_json(), "fact_summary": component["fact_summary"]}

    offer = changes_.stored_card_changes(entry, specs, [], places=True)

    assert (offer is not None and offer.window is not None and bool(offer.places)) is encoded
    assert (offer is None) is not encoded
    assert changes_.stored_unit_change(entry, specs, []) is not None


async def test_a_place_with_no_name_is_never_shown_by_its_ref(pg_engine: AsyncEngine) -> None:
    """The copy's part names no recipient, and the retrieval named no label for Togo."""

    def unnamed(part: dict[str, Any]) -> None:
        part["names"] = [name for name in part["names"] if name["kind"] != "recipient"]

    app = _togo_app(pg_engine, labels={}, title="Aid in 2023 to Togo")
    app.state.studio.place_options = Places()
    changer = Changer()
    changer.title = "Aid in 2023 to Togo"
    async with serving_apis(WindowCopies(described=unnamed)), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Togo")
        )
        app.state.studio.recorder._executor = changer
        germany = {"kind": "places", "role": "origin", "entities": ["country/DEU"]}
        await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", _TOGO_REF["spec_id"], germany)
        )

    offered = frame_of(first, "component.created")["card_changes"]
    assert [p["role"] for p in offered["places"]] == ["origin"]
    assert all(o["label"] != o["id"] for p in offered["places"] for o in p["chosen"])
    write = next(call for call in changer.calls if call["tool"] == "write_component")
    assert "country/" not in write["args"]["intent"]["title"]
    assert write["args"]["intent"]["title"].endswith(", 2015 to 2023")


async def test_a_places_change_while_the_offers_are_stopped_is_capability_unavailable(
    pg_engine: AsyncEngine,
) -> None:
    """The answer comes before the card's offer is read."""
    app = _changes_app(pg_engine)
    app.state.studio.place_options = ApisPlaceOptions(
        base_url="http://apis.test",
        client=_NoDoorApis(),  # ty: ignore[invalid-argument-type] -- the one read the reader makes
    )
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        read = await client.get("/api/studio/places", params=_places_query(), headers=AUTH)
        changed = await client.post(
            "/api/studio/turn", json=change_body("cmp_01unit0001", SPEC, UGANDA), headers=AUTH
        )

    assert [(r.status_code, r.json()["error"]) for r in (read, changed)] == [
        (503, "capability_unavailable"),
        (503, "capability_unavailable"),
    ]


def _only_places_change(part: dict[str, Any]) -> None:
    """The part converts into no other unit, and its coverage states no years."""
    part["alternatives"] = [one for one in part["alternatives"] if one["active"]]
    del part["coverage"]["from"], part["coverage"]["to"]


async def _stop_offers(app: Any) -> list[float]:
    """As with an apis that has no options door. Returns the clock that resumes them."""
    now = [0.0]
    reader = ApisPlaceOptions(
        base_url="http://apis.test",
        client=_NoDoorApis(),  # ty: ignore[invalid-argument-type] -- the one read the reader makes
        clock=lambda: now[0],
    )
    app.state.studio.place_options = reader
    with pytest.raises(PlacesNotServedError):
        await reader(dataset_id=SPEC, role="destination")
    return now


async def _offered_places(client: Any, since: int) -> dict[str, Any]:
    state = await client.get(
        "/api/studio/state", params={"conversation_id": CONVERSATION, "since": since}, headers=AUTH
    )
    (card,) = state.json()["closed_since"][0]["cards"]
    return card["card_changes"]


async def test_a_card_drawn_while_the_offers_are_stopped_offers_places_once_they_resume(
    pg_engine: AsyncEngine,
) -> None:
    """What the card can offer is stored from the card alone."""
    app = _togo_app(pg_engine)
    now = await _stop_offers(app)
    async with serving_apis(WindowCopies(described=_only_places_change)), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Togo")
        )
        now[0] = PLACE_OPTIONS_TTL_S + 1
        app.state.studio.place_options = Places()
        offered = await _offered_places(client, 0)

    assert "card_changes" not in frame_of(first, "component.created")
    assert [p["role"] for p in offered["places"]] == ["destination", "origin"]
    assert "window" not in offered


async def test_a_card_rebuilt_while_the_offers_are_stopped_offers_places_once_they_resume(
    pg_engine: AsyncEngine,
) -> None:
    app = _togo_app(pg_engine)
    app.state.studio.edit_model = _Recreate()
    app.state.studio.place_options = Places()
    async with serving_apis(WindowCopies(described=_only_places_change)), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Togo")
        )
        assert "places" in frame_of(first, "component.created")["card_changes"]
        now = await _stop_offers(app)

        async def edit(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
            if tool == "describe_component":
                return described_component("cmp_01unit0001", _TOGO_REF, "Aid to Togo")
            if tool == "write_component":
                return written_component(
                    "cmp_01unit0009",
                    _TOGO_REF,
                    args["intent"]["title"],
                    entity_labels={"country/TGO": "Togo"},
                )
            return VIEW if tool == "describe_frame" else {"outcome": "ok", "frame_refs": []}

        app.state.studio.recorder._executor = edit
        body = studio_turn_body("make it a table")
        body["component_ref"] = {"component_id": "cmp_01unit0001", "revision": 1, "intent": "edit"}
        rebuilt = await stream_frames(client, "/api/studio/turn", body)
        now[0] = PLACE_OPTIONS_TTL_S + 1
        app.state.studio.place_options = Places()
        offered = await _offered_places(client, 1)

    assert frame_of(rebuilt, "component.created")["replaces"] == "cmp_01unit0001"
    assert "card_changes" not in frame_of(rebuilt, "component.created")
    assert [p["role"] for p in offered["places"]] == ["destination", "origin"]


@pytest.mark.parametrize(
    ("origin", "destination"),
    [
        (
            "International Bank for Reconstruction and Development",
            "Democratic Republic of the Congo",
        ),
        ("I" * 70, "D" * 70),
    ],
    ids=["two-long-labels", "longer-still"],
)
def test_long_places_give_way_before_the_subject(origin: str, destination: str) -> None:
    """The flow falls back to a count of its places."""
    block = spec_block(measure="Official development assistance")
    card = UnitCard(
        spec_id=SPEC,
        args={},
        places={"origin": ["org/IBRD"], "destination": ["country/COD"]},
        labels={"org/IBRD": origin, "country/COD": destination},
    )

    title = _composed_title(block, card, "2010 to 2024")

    assert title == "Official development assistance, 2 places, 2010 to 2024"


def test_unit_words_keep_their_base_year_on_a_card_whose_unit_cannot_change() -> None:
    move = change_move("x", WindowChange(kind="window", start_year=2010, end_year=2024))
    move = replace(move, block=spec_block(CONSTANT_2023, converts=False))
    _, rewrite = redrawn_intent({"type": "line_chart", "title": "t"}, REF, move)

    assert changed_title("Aid in constant 2023 prices, 2015 to 2023", move) == (
        "Aid in constant 2023 prices, 2010 to 2024"
    )
    assert rewrite("y_label", "USD, constant 2023 prices") == "USD, constant 2023 prices"


class _NarrowingSearch(Search):
    """Search whose route 4 part for a retrieval a change of years drew covers only the
    window the retrieval's identity requests, as a data API whose coverage states no
    years beyond the ones asked."""

    narrowed: int = 0

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        answered = await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        identity = self.identity(arguments["spec_id"]) or {}
        window = identity.get("requested_window") or {}
        if window.get("kind") == "range" and answered.meta:
            (part,) = answered.meta[SEARCH_ANSWER_META_KEY]["parts"]
            part["coverage"] = {
                **part["coverage"],
                "from": window["start_year"],
                "to": window["end_year"],
            }
            self.narrowed += 1
        return answered


async def test_a_change_never_shrinks_the_years_a_card_offers(pg_engine: AsyncEngine) -> None:
    """The answer for 2018 to 2020 states no years with data."""
    app = build_app(
        *first_turn(),
        resolver=Answers(),
        executor=ScriptedExecutor(first_turn_results()),
        tool_surface=(search := _NarrowingSearch()),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )
    changer = Changer()
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        narrow = {"kind": "window", "start_year": 2018, "end_year": 2020}
        narrowed = frame_of(
            await stream_frames(
                client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, narrow)
            ),
            "component.created",
        )
        wide = {"kind": "window", "start_year": 1978, "end_year": 2024}
        widened = await stream_frames(
            client,
            "/api/studio/turn",
            change_body(narrowed["component_id"], narrowed["card_changes"]["spec_id"], wide),
        )

    assert search.narrowed >= 1
    window = narrowed["card_changes"]["window"]
    assert (window["first_year"], window["last_year"]) == (1978, 2024)
    assert frame_of(widened, "component.created")["card_changes"]["window"]["start_year"] == 1978


_SUM_OPS = {"spec_id": "ops_" + "c" * 32, "content_version": "ocv_" + "3" * 32}
_SUM_PARAMETERS = {"aggregation": "sum", "group_by": ["time_period", "financingRecipient"]}
# The store has the first retrieval under this pair, minted with extra columns. The data API serves
# it under `_REF`.
_STORED = {"spec_id": SPEC, "content_version": "cv_" + "8" * 32}
# The analysis runner records the retrieval it summed under a third pair.
_RUNNER = {"spec_id": SPEC, "content_version": "cv_" + "7" * 32}


def _sum_recipe(
    stored: Mapping[str, str],
    served: Mapping[str, str],
    parameters: Mapping[str, Any] = _SUM_PARAMETERS,
) -> dict[str, Any]:
    """The store has the retrieval as `stored`, and the data API serves it as `served`."""
    return {
        "schema_version": 1,
        "tree": {
            "frame": dict(_SUM_OPS),
            "op_spec": {
                "identity_version": "ops1",
                "verb": "aggregate",
                "frame_ref": dict(stored),
                "parameters": dict(parameters),
            },
            "inputs": {"frame_ref": {"frame": dict(stored), "root": 0}},
        },
        "roots": [
            {"schema_version": 1, "frame": dict(stored), "dataset": dict(served), "options": {}}
        ],
        "anchor": None,
        "left_out": None,
    }


def _stored_apart(written: dict[str, Any]) -> dict[str, Any]:
    lineage = written[CARD_LINEAGE_KEY]
    (member,) = lineage.lineage
    stored = ProvenanceInput(_STORED["spec_id"], _STORED["content_version"], member.manifest)
    written[CARD_LINEAGE_KEY] = replace(lineage, lineage=(stored,))
    return written


def _on_sum(written: dict[str, Any], ops: Mapping[str, str]) -> dict[str, Any]:
    lineage = written[CARD_LINEAGE_KEY]
    written[CARD_LINEAGE_KEY] = replace(lineage, frame=(ops["spec_id"], ops["content_version"]))
    written["component"]["provenance"]["inputs"] = [dict(ops)]
    return written


class _SummingSearch(Search):
    """Search's resolve, and analysis-mcp's `aggregate`, which answers a sum
    under a pair of its own, or refuses when `refuse`."""

    def __init__(self, *, refuse: bool = False) -> None:
        super().__init__()
        self.summed: list[dict[str, Any]] = []
        self.refuse = refuse
        # By the sum's spec_id: the `dcid:<spec_id>` apis writes on a summed retrieval's series, for
        # the spec the retrieval is served under.
        self.families: dict[str, str] = {}

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        if op != "aggregate":
            return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)
        self.summed.append(dict(arguments))
        if self.refuse:
            return ToolCallResult(
                is_error=True,
                structured_content={"code": "unit_heterogeneous", "message": "two units"},
            )
        digest = hashlib.sha1(json.dumps(arguments, sort_keys=True).encode()).hexdigest()
        self.families["ops_" + digest[:32]] = f"dcid:{arguments['frame_ref']['spec_id']}"
        return ToolCallResult(
            is_error=False,
            structured_content={
                "spec_id": "ops_" + digest[:32],
                "content_version": "ocv_" + "6" * 32,
                "rows": 9,
            },
        )


class _SummedChanger(Changer):
    """Each retrieval is stored under another pair than served. Only a served pair is described."""

    def __init__(
        self,
        provenance: ProvenanceStore,
        *,
        view: list[dict[str, Any]] | None = None,
        facets: Mapping[str, str] | None = None,
        views: Mapping[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        super().__init__()
        self.provenance = provenance
        self.conversation: str | None = None
        self.view = view or []
        self.facets = facets
        # The view of a frame by its spec_id, else `view`.
        self.views = dict(views or {})
        self.stored_only = {_STORED["content_version"]}
        self.served_family: str | None = None

    async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        if tool == "describe_frame":
            self.calls.append({"tool": tool, "args": args})
            if args["frame_ref"]["content_version"] in self.stored_only:
                return {"outcome": "error", "error": {"code": "not_found"}}
            dimensions = self.views.get(args["frame_ref"]["spec_id"], self.view)
            if args["frame_ref"]["spec_id"].startswith("ops_") and self.served_family is not None:
                # A sum's series have the family ref of the spec its retrieval is served under.
                family = {"name": "stat_var", "values": [self.served_family], "plural": False}
                dimensions = [*dimensions, family]
            return {"outcome": "ok", "frame_refs": [], "view": {"dimensions": list(dimensions)}}
        answer = await super().__call__(tool=tool, args=args, **kw)
        if tool == "get_data":
            (ref,) = answer["frame_refs"]
            self.served_family = f"dcid:{ref['spec_id']}"
            stored = {"spec_id": ref["spec_id"], "content_version": "cv_" + "9" * 32}
            self.stored_only.add(stored["content_version"])
            self.conversation = current_conversation_id.get()
            self.provenance.put_retrieval(
                conversation=self.conversation,
                manifest={
                    **version_result(
                        version_facts(dataset=ref["spec_id"], version=ref["content_version"]),
                        frame_ref=stored,
                    ),
                    "artifacts": [{"rendering": SUMMED}],
                },
            )
            answer["store_refs"] = [stored]
        if tool == "write_component":
            answer = _on_sum(answer, args["intent"]["frame_ref"])
            if self.facets is not None:
                answer = _faceted(answer, self.facets)
        return answer


def _summed_app(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    surface: _SummingSearch,
    facets: Mapping[str, str] | None = None,
    parameters: Mapping[str, Any] = _SUM_PARAMETERS,
    year: int | None = None,
) -> tuple[Any, ProvenanceStore]:
    """By year and recipient. With `year`, the card is a key number drawing that year."""

    async def recipe_of(ref: Any) -> dict[str, Any] | None:
        if ref.spec_id != _SUM_OPS["spec_id"]:
            return None
        return _sum_recipe(_RUNNER, REF, parameters)

    monkeypatch.setattr(card_unit, "derived_recipe", recipe_of)
    provenance = ProvenanceStore()
    results = first_turn_results()
    turn = first_turn()
    if year is not None:
        results[-1] = written_component(
            "cmp_01unit0001", REF, f"Aid to Kenya, {year}", (year, year)
        )
        turn = (
            *turn[:2],
            make_charts_call(chart(frame_id_for(REF), type_="stat_card", title=TITLE)),
            *turn[3:],
        )
    results[-1] = _on_sum(_stored_apart(results[-1]), _SUM_OPS)
    if facets is not None:
        results[-1] = _faceted(results[-1], facets)
    app = build_app(
        *turn,
        resolver=Answers(),
        executor=ScriptedExecutor(results),
        tool_surface=surface,  # ty: ignore[invalid-argument-type] -- resolve and aggregate
        engine=pg_engine,
        provenance=provenance,
    )
    # The runner the server builds has the executor's provenance store.
    app.state.studio.provenance = provenance
    return app, provenance


@pytest.mark.parametrize("change", [YEARS, UGANDA], ids=["years", "places"])
async def test_a_card_on_a_sum_changes_by_summing_its_new_retrieval_as_recorded(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any]
) -> None:
    """The card offers years and places, and no unit."""
    surface = _SummingSearch()
    app, provenance = _summed_app(pg_engine, monkeypatch, surface)
    app.state.studio.place_options = Places()
    changer = _SummedChanger(provenance)
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )

    drawn = frame_of(first, "component.created")
    assert "unit_change" not in drawn
    assert drawn["card_changes"]["window"]["first_year"] == 1978
    assert [p["role"] for p in drawn["card_changes"]["places"]] == ["destination", "origin"]
    (fetched,) = changer.asked()
    assert "stat_vars" not in fetched
    (summed,) = surface.summed
    root = {k: v for k, v in summed.items() if k == "frame_ref"}
    assert {k: v for k, v in summed.items() if k != "frame_ref"} == _SUM_PARAMETERS
    write = next(call for call in changer.calls if call["tool"] == "write_component")
    sum_ref = write["args"]["intent"]["frame_ref"]
    assert sum_ref["spec_id"].startswith("ops_") and sum_ref != _SUM_OPS
    assert changer.conversation is not None
    lineage = provenance.get(conversation=changer.conversation, **sum_ref)
    assert lineage is not None
    assert [(m.spec_id, m.content_version) for m in lineage] == [
        (root["frame_ref"]["spec_id"], root["frame_ref"]["content_version"])
    ]
    created = frame_of(frames, "component.created")
    assert created["replaces"] == "cmp_01unit0001"
    assert "window" in created["card_changes"]
    assert "unit_change" not in created


class _SummedHeadlineChanger(_SummedChanger):
    """Drawn at 2022 and stored with a change from 2021."""

    async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        answer = await super().__call__(tool=tool, args=args, **kw)
        if tool == "describe_component":
            answer["component_body"]["stored_intent"] = {**_HEADLINE, "frame_ref": dict(_SUM_OPS)}
            answer["resolved_payload"] = {"component": {"type": "stat_card", "period": "2022"}}
        return answer


async def test_a_headline_on_a_sum_moved_fetches_the_year_it_draws_alone(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A sum's members can differ by year, so two totals of unlike members are not compared."""
    surface = _SummingSearch()
    app, provenance = _summed_app(pg_engine, monkeypatch, surface, year=2022)
    app.state.studio.place_options = Places()
    changer = _SummedHeadlineChanger(provenance)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        await stream_frames(client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA))

    (fetched,) = changer.asked()
    assert fetched["scope"]["window"] == {"kind": "range", "start_year": 2022, "end_year": 2022}


async def test_a_sum_the_analysis_service_refuses_leaves_the_card(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The change ends on the retrieval's step, and nothing is written."""
    surface = _SummingSearch(refuse=True)
    app, provenance = _summed_app(pg_engine, monkeypatch, surface)
    changer = _SummedChanger(provenance)
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )
        read = await client.get(
            "/api/studio/state", params={"conversation_id": CONVERSATION, "since": 0}, headers=AUTH
        )

    assert len(surface.summed) == 1
    assert "write_component" not in [call["tool"] for call in changer.calls]
    failed = [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    assert [f["step_id"] for f in failed] == ["u2"]
    assert frame_of(frames, "message.complete")["text"].startswith("The card is unchanged.")
    (card,) = read.json()["closed_since"][0]["cards"]
    assert card["component_id"] == "cmp_01unit0001"
    assert card["card_changes"] == frame_of(first, "component.created")["card_changes"]


_SUMMED_CARD = card_unit.SummedFrame(
    frame=(_SUM_OPS["spec_id"], _SUM_OPS["content_version"]),
    root=(_STORED["spec_id"], _STORED["content_version"]),
    served=(REF["spec_id"], REF["content_version"]),
    parameters=dict(_SUM_PARAMETERS),
)


_RECORDED_SUM_TITLE = "Total gross ODA disbursements to Kenya for health, 2010 to 2020"
# Recorded from Search: the base year falls after the years it has data for.
_CONSTANT_TITLE = "ODA from the United Kingdom in constant 2024 US dollars, 2010 to 2020"


def _in_constant_2024_dollars_through_2020(move: ChangeMove) -> ChangeMove:
    """Its data ends in 2020, so the unit's base year lies outside the years it offers."""
    block = spec_block({"currency": "USD", "prices": "constant", "base_year": 2024})
    window = move.offer.window
    assert window is not None
    offer = move.offer.model_copy(
        update={"window": window.model_copy(update={"last_year": 2020, "end_year": 2020})}
    )
    return replace(move, block=block, offer=offer)


@pytest.mark.parametrize(
    ("title", "change", "redrawn"),
    [
        (
            _RECORDED_SUM_TITLE,
            WindowChange(kind="window", start_year=2012, end_year=2018),
            "Total gross ODA disbursements to Kenya for health, 2012 to 2018",
        ),
        (
            "Total gross ODA disbursements to Kenya for health, 2012 to 2018",
            WindowChange(kind="window", start_year=2014, end_year=2020),
            "Total gross ODA disbursements to Kenya for health, 2014 to 2020",
        ),
        (
            "Total gross ODA disbursements to Kenya for health, 2014 to 2020",
            PlacesChange(kind="places", role="destination", entities=["country/UGA"]),
            "Total gross ODA disbursements to Uganda for health, 2014 to 2020",
        ),
        (
            _CONSTANT_TITLE,
            WindowChange(kind="window", start_year=2012, end_year=2018),
            "ODA from the United Kingdom in constant 2024 US dollars, 2012 to 2018",
        ),
    ],
    ids=["years", "years-again", "places", "constant-prices"],
)
def test_a_changed_sums_title_keeps_its_measure_as_a_plain_cards_does(
    title: str, change: Any, redrawn: str
) -> None:
    """Health aid to Kenya, changed to 2012 to 2018, then 2014 to 2020, then Uganda."""
    assert _REDRAWS["titles"][0] == _RECORDED_SUM_TITLE
    move = change_move(title, change)
    move = replace(move, card=replace(move.card, total=_SUMMED_CARD))
    if title == _CONSTANT_TITLE:
        move = _in_constant_2024_dollars_through_2020(move)
    stored = {"title": title, "type": "line_chart", "frame_ref": dict(_SUM_OPS)}

    intent, _ = redrawn_intent(stored, dict(_SUM_OPS), move)

    assert intent["title"] == redrawn


@pytest.mark.parametrize(
    "change",
    [
        WindowChange(kind="window", start_year=2010, end_year=2024),
        PlacesChange(kind="places", role="destination", entities=["country/UGA"]),
    ],
    ids=["years", "places"],
)
@pytest.mark.parametrize(
    "title",
    [
        "Total ODA from 32 donors to Kenya, 2015 to 2023",
        "Aid to Kenya, 8 largest of 36, 2015 to 2023",
    ],
    ids=["donors", "largest"],
)
def test_a_changed_sums_title_and_labels_count_no_members(change: Any, title: str) -> None:
    """A change can alter how many members a sum adds."""
    (what,) = [
        part["text"]
        for part in _REDRAWS["block_labels"]["resolved"]["sentence_plan"]
        if part.get("axis") == "what"
    ]
    block = spec_block(measure=what)
    move = replace(change_move(title, change), block=block)
    move = replace(move, card=replace(move.card, total=_SUMMED_CARD))
    stored = {"title": title, "type": "line_chart", "frame_ref": dict(_SUM_OPS)}

    intent, rewrite = redrawn_intent(stored, dict(_SUM_OPS), move)

    assert not {"32", "36", "8"} & set(re.findall(r"\d+", intent["title"]))
    assert intent["title"].startswith(what)
    assert rewrite("y_label", "Sum over 32 donors") is None
    assert rewrite("y_label", "USD, current prices") == "USD, current prices"


def _facet(axis: str, *values: str) -> dict[str, Any]:
    return {
        "name": axis,
        "values": list(values),
        "plural": len(values) > 1,
        "total_count": len(values),
    }


@pytest.mark.parametrize(
    "view",
    [
        [_facet("unit", "CurrencyUSD", "CurrencyEUR")],
        [_facet("unit", "CurrencyEUR")],
        [_facet("measurementMethod", "GrantEquivalent", "Flows")],
        [_facet("provenance", "provenance/OECDCRS")],
    ],
    ids=["two-units", "another-unit", "two-methods", "another-source"],
)
async def test_a_sum_whose_new_retrieval_is_counted_otherwise_is_refused_before_it_is_summed(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, view: list[dict[str, Any]]
) -> None:
    """Two units or methods, or another than the card's, would sum unlike figures."""
    surface = _SummingSearch()
    app, provenance = _summed_app(pg_engine, monkeypatch, surface, facets=_ELECTED)
    held = [_facet(axis, ref) for axis, ref in _ELECTED.items()]
    changer = _SummedChanger(provenance, view=view, views={SPEC: held})
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )

    assert len(changer.asked()) == 1
    described = [c["args"]["frame_ref"] for c in changer.calls if c["tool"] == "describe_frame"]
    assert described[-1]["spec_id"] != SPEC
    assert surface.summed == []
    assert "write_component" not in [call["tool"] for call in changer.calls]
    failed = [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    assert [f["step_id"] for f in failed] == ["u2"]
    assert frame_of(frames, "message.complete")["text"].startswith("The card is unchanged.")


async def test_a_sum_binds_the_facets_its_series_share_and_checks_them_again(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refetch binds all three, and the redrawn sum is checked for them."""
    surface = _SummingSearch()
    app, provenance = _summed_app(pg_engine, monkeypatch, surface, facets=_ELECTED)
    view = [_facet(axis, ref) for axis, ref in _ELECTED.items()]
    changer = _SummedChanger(provenance, view=view, facets=_ELECTED)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )

    (fetched,) = changer.asked()
    assert fetched["scope"]["facets"] == _ELECTED_BOUND
    assert len(surface.summed) == 1
    assert frame_of(frames, "component.created")["replaces"] == "cmp_01unit0001"


class _UnitBindingChanger(_SummedChanger):
    """A new retrieval has only the unit its fetch binds, else all of `units`."""

    def __init__(self, provenance: ProvenanceStore, units: list[str]) -> None:
        super().__init__(provenance, views={SPEC: [_facet("unit", *units)]})
        self.units = units

    async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        if tool == "describe_frame" and self.asked():
            bound = ((self.asked()[-1].get("scope") or {}).get("facets") or {}).get("unit")
            self.view = [_facet("unit", *([bound["ref"]] if bound else self.units))]
        return await super().__call__(tool=tool, args=args, **kw)


async def test_a_sum_pinned_to_one_unit_binds_it_on_the_new_retrieval(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`aggregate` sums the pinned unit's rows alone."""
    units = ["CurrencyEUR", "CurrencyUSD"]
    pinned = {**_SUM_PARAMETERS, "unit": f"dcid:{units[1]}"}
    surface = _SummingSearch()
    app, provenance = _summed_app(pg_engine, monkeypatch, surface, parameters=pinned)
    changer = _UnitBindingChanger(provenance, units)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )

    (fetched,) = changer.asked()
    assert fetched["scope"]["facets"]["unit"] == {"ref": units[1]}
    (summed,) = surface.summed
    assert summed["unit"] == pinned["unit"]
    assert frame_of(frames, "component.created")["replaces"] == "cmp_01unit0001"


class _BindingChanger(_SummedChanger):
    """Refuses a select naming a `stat_var` the frame lacks. The stored one names the sum's family."""

    def __init__(self, provenance: ProvenanceStore, surface: _SummingSearch) -> None:
        super().__init__(provenance)
        self.surface = surface
        self.card_frame = dict(_SUM_OPS)
        self.written: list[dict[str, Any]] = []

    def family(self, spec_id: str) -> str | None:
        return {_SUM_OPS["spec_id"]: f"dcid:{SPEC}", **self.surface.families}.get(spec_id)

    async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        if tool == "describe_component":
            self.calls.append({"tool": tool, "args": args})
            stored = described_component(args["component_id"], self.card_frame, self.title)
            intent = stored["component_body"]["stored_intent"]
            intent["select"] = {"stat_var": self.family(self.card_frame["spec_id"])}
            return stored
        if tool == "write_component":
            intent = args["intent"]
            held = self.family(intent["frame_ref"]["spec_id"])
            named = intent["select"].get("stat_var")
            missing = [v for v in (named if isinstance(named, list) else [named]) if v != held]
            if missing:
                self.calls.append({"tool": tool, "args": args})
                return {
                    "outcome": "refusal",
                    "refusal": {
                        "code": "binding_invalid",
                        "retry_mode": "correct_and_retry",
                        "fix": None,
                        "message": f"'stat_var' does not hold value(s) {missing}",
                    },
                }
            self.written.append(intent)
            self.card_frame = dict(intent["frame_ref"])
        return await super().__call__(tool=tool, args=args, **kw)


@pytest.mark.parametrize(
    ("change", "then"), [(YEARS, UGANDA), (UGANDA, YEARS)], ids=["years", "places"]
)
async def test_a_changed_sum_selects_the_family_its_new_retrieval_is_summed_under(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, Any],
    then: dict[str, Any],
) -> None:
    """A change replaces the spec the ref names. A second change must work as the first did."""
    surface = _SummingSearch()
    app, provenance = _summed_app(pg_engine, monkeypatch, surface)
    app.state.studio.place_options = Places()
    changer = _BindingChanger(provenance, surface)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )
        created = frame_of(frames, "component.created")
        again = await stream_frames(
            client, "/api/studio/turn", change_body(created["component_id"], SPEC, then)
        )

    assert len(changer.asked()) == 2
    assert [intent["select"] for intent in changer.written] == [
        {"stat_var": f"dcid:{summed['frame_ref']['spec_id']}"} for summed in surface.summed
    ]
    assert changer.written[0]["select"] != {"stat_var": f"dcid:{SPEC}"}
    assert created["replaces"] == "cmp_01unit0001"
    entry = app.state.studio.store.current(PRINCIPAL, CONVERSATION).components[
        created["component_id"]
    ]
    assert entry["summed_with"] == {"tool": "aggregate", "arguments": _SUM_PARAMETERS}
    offer = created["card_changes"]
    assert "window" in offer
    if change is UGANDA:
        (places,) = [p for p in offer["places"] if p["role"] == "destination"]
        assert [o["id"] for o in places["chosen"]] == change["entities"]
    redrawn = frame_of(again, "component.created")
    assert redrawn["replaces"] == created["component_id"]


_REDRAWS = json.loads(
    (
        Path(__file__).parents[2] / "fixtures" / "cards" / "recorded_changed_sum_redraws.json"
    ).read_text()
)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("years", WindowChange(kind="window", start_year=2012, end_year=2018)),
        ("places", PlacesChange(kind="places", role="destination", entities=["country/UGA"])),
    ],
    ids=["years", "places"],
)
def test_a_recorded_sums_redraw_selects_only_what_its_new_frame_holds(
    name: str, change: Any
) -> None:
    """The stored select names the old spec's family ref, which each new sum frame lacks."""
    recorded = _REDRAWS["changes"][name]
    stored = _REDRAWS["stored_intent"]
    old = _REDRAWS["old_served"]
    held = {dim["name"]: dim["values"] for dim in recorded["view"]["dimensions"]}
    assert stored["select"]["stat_var"] == f"dcid:{old['spec_id']}"
    assert stored["select"]["stat_var"] not in held["stat_var"]
    manifest = recorded["derived_manifest"]
    move = change_move(stored["title"], change)
    total = card_unit.SummedFrame(
        frame=(stored["frame_ref"]["spec_id"], stored["frame_ref"]["content_version"]),
        root=(old["spec_id"], old["content_version"]),
        served=(old["spec_id"], old["content_version"]),
        parameters=manifest["recipe"]["tree"]["op_spec"]["parameters"],
    )
    move = replace(move, card=replace(move.card, total=total))
    frame_ref = {"spec_id": manifest["spec_id"], "content_version": manifest["content_version"]}

    intent, _ = redrawn_intent(
        stored, frame_ref, move, family=(old["spec_id"], recorded["served"]["spec_id"])
    )

    for column, value in intent["select"].items():
        assert set(value if isinstance(value, list) else [value]) <= set(held[column])
    assert intent["frame_ref"] == frame_ref


class _UnreadRows:
    async def rows(self, query: Any) -> None:
        del query

    async def kinds(self) -> None:
        return None


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("years", WindowChange(kind="window", start_year=2012, end_year=2018)),
        ("places", PlacesChange(kind="places", role="destination", entities=["country/UGA"])),
    ],
    ids=["years", "places"],
)
async def test_a_recorded_sums_redraw_decides_the_family_its_new_frame_holds(
    name: str, change: Any
) -> None:
    """Decided over each new sum frame's recorded view."""
    recorded = _REDRAWS["changes"][name]
    stored = _REDRAWS["stored_intent"]
    old = _REDRAWS["old_served"]
    manifest = recorded["derived_manifest"]
    move = change_move(stored["title"], change)
    total = card_unit.SummedFrame(
        frame=(stored["frame_ref"]["spec_id"], stored["frame_ref"]["content_version"]),
        root=(old["spec_id"], old["content_version"]),
        served=(old["spec_id"], old["content_version"]),
        parameters=manifest["recipe"]["tree"]["op_spec"]["parameters"],
    )
    move = replace(move, card=replace(move.card, total=total))
    frame_ref = {"spec_id": manifest["spec_id"], "content_version": manifest["content_version"]}
    draft, _ = redrawn_intent(
        stored, frame_ref, move, family=(old["spec_id"], recorded["served"]["spec_id"])
    )
    view = recorded["view"]

    request = revised_request(stored, _redrawn_edit(stored, draft, move), view)
    assert request is not None
    card, _ = await decide_with_reads(
        request,
        view,
        ChartFacts(rolls=False, reads_kinds=False),
        Placement(),
        reader=_UnreadRows(),
        frame_ref=frame_ref,
        limits=LIMITS,
    )

    assert isinstance(card, ChartIntent), card
    family = f"dcid:{recorded['served']['spec_id']}"
    assert card.select["stat_var"] == family
    (held,) = [dim["values"] for dim in view["dimensions"] if dim["name"] == "stat_var"]
    assert held == [family]


async def test_a_years_change_written_over_unread_rows_drops_its_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A select of every series needs its rows. The change's basis compares the old frame's years."""
    _rows_at(monkeypatch, None)
    stored = {**_HEADLINE, "select": {}}
    move = change_move(stored["title"], WindowChange(kind="window", start_year=2020, end_year=2020))
    frame_ref = {"spec_id": "spec_" + "2" * 32, "content_version": "cv_" + "2" * 32}
    draft, _ = redrawn_intent(stored, frame_ref, move)

    async def recorder(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        assert tool == "describe_frame", tool
        view = _fetched_view(["country/KEN"], 2020, 2020)
        return {"outcome": "ok", "frame_refs": [], "view": view}

    decided = await redrawn(
        recorder,  # ty: ignore[invalid-argument-type] -- the one tool the redraw calls
        stored=stored,
        draft=draft,
        move=move,
        frame_ref=frame_ref,
        pair=frame_ref,
        write_deadline_s=30.0,
    )

    assert isinstance(decided, decide.EditDecided), decided
    assert "change" not in decided.written
    assert "window" not in decided.written
    assert decided.written["select"] == {}
    assert decided.written["frame_ref"] == frame_ref
    assert decided.sentence == (
        "The card shows its value with no change: the data could not be read just now to check it."
    )


def _ending(frames: list[dict[str, Any]]) -> list[tuple[str, ...]]:
    return [
        (f["event"], f["step_id"], f["status"]) if f["event"] == "activity.step" else (f["event"],)
        for f in frames
    ]


async def test_a_refused_sum_ends_as_a_plain_cards_refused_change(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The site gives the allowance back for a refusal before the stream, or one with no card."""
    plain_app = _changes_app(pg_engine)
    async with app_client(plain_app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        plain_app.state.studio.recorder._executor = Changer(rows=0)
        plain = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )
        plain_early = await client.post(
            "/api/studio/turn",
            json=change_body("cmp_01unit0001", SPEC, {**YEARS, "start_year": 1900}),
            headers=AUTH,
        )

    surface = _SummingSearch(refuse=True)
    app, provenance = _summed_app(pg_engine, monkeypatch, surface)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = _SummedChanger(provenance)
        summed = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )
        summed_early = await client.post(
            "/api/studio/turn",
            json=change_body("cmp_01unit0001", SPEC, {**YEARS, "start_year": 1900}),
            headers=AUTH,
        )

    assert len(surface.summed) == 1
    assert _ending(summed) == _ending(plain)
    assert (summed_early.status_code, summed_early.json()) == (
        plain_early.status_code,
        plain_early.json(),
    )


_RECORDED_CARDS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "cards" / "recorded_card_selects.json").read_text()
)


def _recorded_move(name: str, role: str, chosen: list[str], entities: list[str]) -> Any:
    """The stored intent has the card's recorded type, title and select."""
    card = _RECORDED_CARDS[name]
    change = PlacesChange(kind="places", role=role, entities=entities)
    offer = CardChanges(
        spec_id=SPEC,
        places=[
            PlacesOffer(
                role=role, multiple=True, chosen=[PlaceOption(id=ref, label=ref) for ref in chosen]
            )
        ],
    )
    move = ChangeMove(
        "cmp_01unit0001",
        card["title"],
        UnitCard(spec_id=SPEC, args={}),
        change,
        DatasetEdit.model_validate(
            {"base": SPEC, "set": {"roles": {definition_role(role): list(entities)}}}
        ),
        None,
        "",
        offer,
        spec_block(),
        old=tuple(chosen),
        new=tuple(entities),
    )
    stored = {"type": card["type"], "title": card["title"], "select": card["written_select"]}
    return stored, move


def test_a_change_of_a_recorded_recipient_writes_the_select_the_live_redraw_wrote() -> None:
    """The recorded card writes no recipient in its select."""
    stored, move = _recorded_move("debt_kenya", "destination", ["country/KEN"], ["country/UGA"])
    assert "financingRecipient" not in stored["select"]

    intent, _ = redrawn_intent(stored, dict(REF), move)

    assert intent["select"] == _RECORDED_CARDS["debt_uganda_after_change"]["written_select"]


@pytest.mark.parametrize(
    ("role", "chosen", "entities", "column", "written"),
    [
        ("destination", ["country/KEN"], ["country/UGA"], "financingRecipient", "country/UGA"),
        (
            "origin",
            None,
            ["country/CAN", "country/GBR"],
            "financingProvider",
            ["country/CAN", "country/GBR"],
        ),
    ],
    ids=["destination", "origin"],
)
def test_a_change_of_one_role_beside_another_listed_dimension_rewrites_its_column_alone(
    role: str, chosen: list[str] | None, entities: list[str], column: str, written: Any
) -> None:
    """The eight providers are written as a list and the one recipient as one value."""
    recorded = _RECORDED_CARDS["health_aid_kenya_by_provider"]["written_select"]
    shown = chosen if chosen is not None else recorded["financingProvider"]
    stored, move = _recorded_move("health_aid_kenya_by_provider", role, shown, entities)

    intent, _ = redrawn_intent(stored, dict(REF), move)

    assert intent["select"][column] == written
    assert {k: v for k, v in intent["select"].items() if k != column} == {
        k: v for k, v in recorded.items() if k != column
    }


def test_a_change_of_places_leaves_another_role_naming_the_same_place() -> None:
    """Kenya is named as both provider and recipient."""
    stored, move = _recorded_move(
        "health_aid_kenya_by_provider", "destination", ["country/KEN"], ["country/UGA"]
    )
    stored["select"] = {**stored["select"], "financingProvider": ["country/KEN"]}

    intent, _ = redrawn_intent(stored, dict(REF), move)

    assert intent["select"]["financingRecipient"] == "country/UGA"
    assert intent["select"]["financingProvider"] == ["country/KEN"]


_CRS = _RECORDED_CARDS["health_aid_kenya_summed"]["fact_summary"]["series"][0]["coordinates"][
    "provenance"
]


@pytest.mark.parametrize(("source", "summed"), [(_CRS, True), ("provenance/OECDDAC2A", False)])
async def test_a_sum_keeps_the_source_its_retrieval_was_counted_in(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, source: str, summed: bool
) -> None:
    """The sum's series name no source, so it is read from the retrieval's frame."""
    surface = _SummingSearch()
    app, provenance = _summed_app(pg_engine, monkeypatch, surface)
    changer = _SummedChanger(
        provenance,
        views={REF["spec_id"]: [_facet("provenance", _CRS)]},
        view=[_facet("provenance", source)],
    )
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )

    (fetched,) = changer.asked()
    assert fetched["scope"]["facets"]["provenance"] == {"ref": _CRS}
    assert len(surface.summed) == (1 if summed else 0)
    if not summed:
        assert frame_of(frames, "message.complete")["text"].startswith("The card is unchanged.")
        return
    created = frame_of(frames, "component.created")
    entry = app.state.studio.store.current(PRINCIPAL, CONVERSATION).components[
        created["component_id"]
    ]
    assert entry["summed_with"] == {"tool": "aggregate", "arguments": _SUM_PARAMETERS}


async def test_a_card_change_mark_reads_only_on_the_turn_it_was_written_for(
    pg_engine: AsyncEngine,
) -> None:
    """A release that does not know the mark leaves it as written while the turn index moves on."""
    app = _changes_app(pg_engine)
    async with app_client(app) as client:
        frames = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = Changer()
        await stream_frames(
            client, "/api/studio/turn", _years_step(frame_of(frames, "component.created"))
        )

        async def read() -> dict[str, Any]:
            app.state.studio.store.evict(PRINCIPAL, CONVERSATION)
            response = await client.get(
                "/api/studio/state",
                params={"conversation_id": CONVERSATION, "since": 0},
                headers=AUTH,
            )
            return response.json()

        changed = await read()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "UPDATE conversations SET turn_state = turn_state || "
                    "jsonb_build_object('turn_index', (turn_state ->> 'turn_index')::int + 1)"
                )
            )
        later = await read()

    assert changed["turn"]["index"] == 2
    assert changed["turn"]["card_change"]["kind"] == "window"
    assert later["turn"]["index"] == 3
    assert "card_change" not in later["turn"]


# Over these years a fetch serves money in constant prices by default.
_TREND = {"window": {"kind": "range", "start_year": 2010, "end_year": 2022}}


@pytest.mark.parametrize(
    ("drawn", "kept"),
    [("CurrencyUSD", False), ("ConstantUSD_2023", True)],
    ids=["served-in-another-unit", "served-in-the-drawn-unit"],
)
def test_a_gated_change_redraws_the_card_without_a_unit_it_no_longer_serves(
    drawn: str, kept: bool
) -> None:
    """The card is read through the series that serves the part in constant 2023 US dollars."""
    card = UnitCard(
        spec_id=SPEC,
        args={"stat_vars": "sum"},
        facets={"unit": drawn, "provenance": "provenance/ONEDAC2a"},
    )
    link = {"part": SPEC, "unit": CONSTANT_2023, "sibling": None, "facets": None}
    series = default_series()
    read = reads_.Read(
        spec_id=series,
        edit=None,
        specs={},
        readings=[],
        phrase="for 2010 to 2022",
        served=Served(series, None, dict(_TREND), link),
    )

    redrawn = gate.gated_card(card, read, lambda _spec: None)

    assert (redrawn.spec_id, redrawn.dataset_id) == (series, None)
    assert redrawn.facets == (
        {"unit": drawn, "provenance": "provenance/ONEDAC2a"}
        if kept
        else {"provenance": "provenance/ONEDAC2a"}
    )


async def test_a_change_of_a_card_drawn_in_another_unit_follows_the_users_pick() -> None:
    """The change drops the card's unit from the part's facets."""
    part = spec_block()
    conversation = ConversationState(conversation_id="c1")
    decision = decided(UnitChoice.model_validate(CONSTANT_2023), source="user")
    conversation.turns = [
        {"specs": {SPEC: part}, "price_decisions": {part_identity(part, SPEC): decision}}
    ]
    move = change_move(
        "France's aid to Kenya", WindowChange(kind="window", start_year=2010, end_year=2022)
    )
    search = Search()
    changer = Changer(search=search)
    read = await gate.read_change(search, move, conversation)  # ty: ignore[invalid-argument-type] -- Search's resolve alone
    assert isinstance(read, reads_.Read)

    gated = await gate.gated_fetch(
        search,  # ty: ignore[invalid-argument-type] -- Search's resolve alone
        changer,  # ty: ignore[invalid-argument-type] -- the one tool a change calls
        conversation,
        move,
        gate.changed_card(move, read),
        read,
        {"unit": {"ref": "CurrencyUSD"}},
    )

    assert not isinstance(gated, str)
    _, served = gated
    (fetched,) = changer.asked()
    assert fetched["spec_id"] == served.spec_id == default_series()
    assert "unit" not in ((fetched.get("scope") or {}).get("facets") or {})


# As a trend fetch of France's aid to Kenya binds it.
_PROVENANCE = {"provenance": {"ref": "provenance/ONEDAC2a"}}


class _DefaultSearch(Search):
    """`Search`, refusing every resolve once `refuses` is set, each refused in `refused`."""

    def __init__(self) -> None:
        super().__init__()
        self.refuses = False
        self.refused: list[dict[str, Any]] = []

    async def call_tool(
        self, *, op: str, arguments: Any, on_progress: ProgressCallback | None = None
    ) -> ToolCallResult:
        if self.refuses:
            self.refused.append(dict(arguments))
            return ToolCallResult(is_error=True, structured_content=dict(_NOT_RESOLVED))
        return await super().call_tool(op=op, arguments=arguments, on_progress=on_progress)


def _defaulted_app(
    pg_engine: AsyncEngine,
    edit_model: Any = None,
    *,
    facets: Mapping[str, Any] | None = None,
    series: str | None = None,
) -> tuple[Any, _DefaultSearch, str, dict[str, str]]:
    """The card is drawn on the series a default serves the part through."""
    series = series or default_series(facets)
    ref = {"spec_id": series, "content_version": "cv_" + "4" * 32}
    search = _DefaultSearch()
    scope = {**_TREND, **({"facets": dict(facets)} if facets else {})}
    app = build_app(
        search_call("aid from France to Kenya"),
        fetch_call(SPEC, stat_vars="sum", edit=fetch_edit(scope)),
        make_charts_call(chart(frame_id_for(ref), type_=TYPE, title=TITLE)),
        text_part("Here is the card."),
        resolver=Answers(search=search),
        executor=ScriptedExecutor(
            [
                {"outcome": "ok", "frame_refs": [ref], "summary": "fetched"},
                VIEW,
                written_component("cmp_01unit0001", ref, TITLE),
            ]
        ),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- Search's resolve alone
        definition_surface=search,
        engine=pg_engine,
        edit_model=edit_model,
    )
    app.state.studio.place_options = Places()
    return app, search, series, ref


async def _defaulted_card_changed(
    pg_engine: AsyncEngine, *, stale: bool = False, refuses: bool = False
) -> tuple[Any, list[dict[str, Any]], Changer, _DefaultSearch, str]:
    """To Uganda. Search may refuse, and with `stale` data-mcp no longer has the series."""
    app, search, series, _ = _defaulted_app(pg_engine)
    changer = Changer(search=search)
    if stale:
        changer.stale.add(series)
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        assert frame_of(first, "component.created")["card_changes"]["spec_id"] == series
        app.state.studio.recorder._executor = changer
        search.refuses = refuses
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", series, UGANDA)
        )
    return app, frames, changer, search, series


@pytest.mark.parametrize("facets", [None, _PROVENANCE], ids=["no-facets", "provenance"])
async def test_an_edit_card_rebuild_of_a_defaulted_card_names_the_part(
    pg_engine: AsyncEngine, facets: dict[str, Any] | None
) -> None:
    """Both name the part its series stood for, never the series."""
    app, search, series, _ = _defaulted_app(pg_engine, edit_model=_Recreate(), facets=facets)
    changer = Changer(search=search)

    async def edit_tools(*, tool: str, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        drawn = {"spec_id": changer.redrawn[-1], "content_version": "cv_" + "5" * 32}
        if tool == "describe_component":
            return described_component(args["component_id"], drawn, TITLE)
        if tool == "write_component":
            return written_component("cmp_01unit0009", drawn, "Aid to Uganda")
        return VIEW if tool == "describe_frame" else {"outcome": "ok", "frame_refs": []}

    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        changed = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", series, UGANDA)
        )
        app.state.studio.recorder._executor = edit_tools
        body = studio_turn_body("make it a table")
        changed_id = frame_of(changed, "component.created")["component_id"]
        body["component_ref"] = {"component_id": changed_id, "revision": 1, "intent": "edit"}
        await stream_frames(client, "/api/studio/turn", body)

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    entry = conversation.components["cmp_01unit0009"]
    assert entry[FETCHED_KEY]["spec_id"] == SPEC
    assert entry[FETCHED_KEY]["edit"]["set"]["roles"] == {
        "provider": ["country/FRA"],
        "recipient": ["country/UGA"],
    }
    changed_entry = conversation.components[changed_id]
    assert changed_entry[FETCHED_KEY]["spec_id"] == SPEC
    assert changed_entry[FETCHED_KEY]["edit"]["set"]["roles"] == {"recipient": ["country/UGA"]}
    expected = {key: facet["ref"] for key, facet in (facets or {}).items()}
    assert (changed_entry[FETCHED_KEY]["edit"]["set"].get("facets") or {}) == expected
    assert (
        f"get_data {json.dumps(changed_entry[FETCHED_KEY], sort_keys=True)}"
        in conversation.turns[1]["user"]
    )
    assert entry[reads_.UNIT_SERVED_KEY]["unit"] == CONSTANT_2023
    conversation.begin_turn()
    assert series not in json.dumps(conversation.conversation_digest_state())


async def test_a_place_change_of_a_defaulted_card_names_no_series(
    pg_engine: AsyncEngine,
) -> None:
    """The model knows the part, so the record, digest and ledger name that."""
    app, frames, changer, _, series = await _defaulted_card_changed(pg_engine)
    created = frame_of(frames, "component.created")

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    record = conversation.turns[-1]
    entry = conversation.components[created["component_id"]]
    assert entry[FETCHED_KEY] == {
        "spec_id": SPEC,
        "edit": {"set": {"roles": {"recipient": ["country/UGA"]}}},
    }
    assert f"get_data {json.dumps(entry[FETCHED_KEY], sort_keys=True)}" in record["user"]
    assert entry[reads_.UNIT_SERVED_KEY]["source"] == "default"
    conversation.begin_turn()
    surfaces = {
        "record": record["user"],
        "readings": record.get("readings") or [],
        "digest": conversation.conversation_digest_state(),
        # The ledger's `unit_defaults` links each series to its part for closing prices. The model
        # reads its readings.
        "ledger": (conversation.prior_ledger_state() or {}).get("readings"),
    }

    assert {name: series in json.dumps(shown) for name, shown in surfaces.items()} == dict.fromkeys(
        surfaces, False
    )
    # The turn has no identity or reading of the retrieval the card drew.
    drawn = changer.redrawn[-1]
    assert drawn not in json.dumps([surfaces["readings"], record.get("identities") or {}])


def _resolves(search: Search) -> list[dict[str, Any]]:
    """Edits that leave places alone, apart from reads of a change's retrievals."""
    return [posted for posted in search.posted if "roles" not in posted.get("set", {})]


async def test_a_place_change_keeps_a_defaulted_cards_constant_unit(
    pg_engine: AsyncEngine,
) -> None:
    """The series' identity binds the unit and facets, and leaves the places to the scope."""
    _, frames, changer, search, series = await _defaulted_card_changed(pg_engine)
    created = frame_of(frames, "component.created")

    (fetched,) = changer.asked()
    assert fetched["spec_id"] == series
    assert fetched["scope"]["entities"]["destination"] == ["dcid:country/UGA"]
    # The first turn's default alone resolved the series.
    assert [search.stored(posted) for posted in _resolves(search)] == [series]
    assert created["unit_change"]["offer"]["start"] == CONSTANT_2023
    assert created["unit_change"]["spec_id"] == fetched["spec_id"]


async def test_a_place_change_of_a_stale_defaulted_card_resolves_its_part_once(
    pg_engine: AsyncEngine,
) -> None:
    """`get_data` refuses the card's series, which data-mcp no longer has."""
    _, frames, changer, search, series = await _defaulted_card_changed(pg_engine, stale=True)

    fetches = [fetched["spec_id"] for fetched in changer.asked()]
    assert fetches == [series, series]
    assert [search.stored(posted) for posted in _resolves(search)] == [series, series]
    assert frame_of(frames, "component.created")["unit_change"]["offer"]["start"] == CONSTANT_2023


_IN_2023 = {"window": {"kind": "range", "start_year": 2023, "end_year": 2023}}


@pytest.mark.parametrize(
    ("change", "since", "by_default"),
    [
        pytest.param(
            {"kind": "window", "start_year": 2020, "end_year": 2020}, _TREND, True, id="year"
        ),
        pytest.param(UGANDA, _TREND, True, id="place"),
        pytest.param(
            {"kind": "window", "start_year": 2020, "end_year": 2020},
            {**_TREND, "facets": {"unit": {"ref": "CurrencyUSD"}}},
            False,
            id="current-asked-since",
        ),
    ],
)
async def test_a_changed_card_keeps_its_own_prices_whatever_its_data_was_read_in_since(
    pg_engine: AsyncEngine, change: dict[str, Any], since: dict[str, Any], by_default: bool
) -> None:
    """The card draws 2023 in current prices. The next turn reads its data over `since`."""
    search = _DefaultSearch()
    year = "Aid to Kenya, 2023"
    app = build_app(
        search_call("aid from France to Kenya"),
        fetch_call(SPEC, stat_vars="sum", edit=fetch_edit(_IN_2023)),
        make_charts_call(chart(frame_id_for(REF), type_="stat_card", title=year)),
        text_part("Here is the card."),
        fetch_call(SPEC, stat_vars="sum", edit=fetch_edit(since)),
        text_part("It grew."),
        resolver=Answers(search=search),
        executor=ScriptedExecutor(
            [
                {"outcome": "ok", "frame_refs": [REF], "summary": "fetched"},
                VIEW,
                written_component("cmp_01unit0001", REF, year, (2023, 2023)),
                {"outcome": "ok", "frame_refs": [_new_ref(default_series())], "summary": "fetched"},
                VIEW,
            ]
        ),
        tool_surface=search,  # ty: ignore[invalid-argument-type] -- Search's resolve alone
        definition_surface=search,
        engine=pg_engine,
    )
    app.state.studio.place_options = Places()
    changer = Changer(search=search)
    changer.title = year
    changer.type = "stat_card"
    async with app_client(app) as client:
        for question in ("France's aid to Kenya in 2023", "How did it grow?"):
            await stream_frames(client, "/api/studio/turn", studio_turn_body(question))
        before = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns[-1]
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )

    (shown,) = before["money_shown"]
    assert (shown["unit"] == CONSTANT_2023) is by_default
    assert [fetched["spec_id"] for fetched in changer.asked()] == [SPEC]
    assert frame_of(frames, "component.created")["unit_change"]["offer"]["start"] == _CURRENT
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    assert conversation.turns[-1]["money_shown"] == [{"unit": _CURRENT, "by_default": by_default}]


async def test_a_unit_change_of_a_defaulted_card_is_the_users_decision_on_its_part(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The price gate records it on the card's series and on its part."""
    app, search, series, _ = _defaulted_app(pg_engine)
    changer = Changer(search=search)
    gated: list[tuple[str, Any]] = []
    serve_part = gate.serve_part

    async def spied(state: Any, **kwargs: Any) -> Any:
        identity = part_identity(kwargs["block"], kwargs["part"])
        gated.append((kwargs["part"], price_decision(state, identity, kwargs["part"])))
        return await serve_part(state, **kwargs)

    monkeypatch.setattr(gate, "serve_part", spied)
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = changer
        created = frame_of(first, "component.created")
        await stream_frames(
            client,
            "/api/studio/turn",
            apply_body(created["component_id"], created["unit_change"]["spec_id"], _CURRENT),
        )

    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    conversation.begin_turn()
    user = {
        "unit": _CURRENT,
        "route": None,
        "source": "user",
        "reason": None,
        "after": [1, 0],
    }
    assert [conversation.price_decision(spec) for spec in (series, SPEC)] == [user, user]
    assert (conversation.prior_ledger_state() or {})["money_shown"] == [
        {"unit": user["unit"], "by_default": False}
    ]
    (drawn,) = [args["spec_id"] for args in changer.asked()]
    assert gated == [(drawn, user)]


async def test_a_place_change_search_refuses_in_a_defaulted_cards_unit_is_refused(
    pg_engine: AsyncEngine,
) -> None:
    """The user must not read the refusal written for the model."""
    _, frames, changer, _, series = await _defaulted_card_changed(
        pg_engine, stale=True, refuses=True
    )

    assert [fetched["spec_id"] for fetched in changer.asked()] == [series]
    assert not [frame for frame in frames if frame["event"] == "component.created"]
    failed = [f for f in frames if f["event"] == "activity.step" and f["status"] == "failed"]
    sentences = {
        failure_detail({"code": HarnessCode.UNIT_NOT_SERVED.value, "retry_mode": mode.value})
        for mode in RetryMode
    }
    assert [f["detail"] in sentences for f in failed] == [True]
    text = frame_of(frames, "message.complete")["text"]
    assert text == f"The card is unchanged. {failed[0]['detail']}"


async def test_a_years_change_of_a_card_in_constant_prices_keeps_them() -> None:
    """The conversation has the part's `default` in current prices."""
    part = spec_block()
    conversation = ConversationState(conversation_id="c1")
    decision = decided(UnitChoice.model_validate(_CURRENT), source="default")
    link = {"part": SPEC, "unit": CONSTANT_2023, "facets": None}
    conversation.turns = [
        {
            "specs": {SPEC: part},
            "price_decisions": {part_identity(part, SPEC): decision},
            "unit_defaults": {default_series(): [link]},
        }
    ]
    move = change_move(
        "France's aid to Kenya", WindowChange(kind="window", start_year=2010, end_year=2022)
    )
    move = replace(
        move,
        card=replace(move.card, spec_id=default_series()),
        edit=move.edit.model_copy(update={"base": default_series()}),
    )
    search = Search()
    changer = Changer(search=search)
    read = await gate.read_change(search, move, conversation)  # ty: ignore[invalid-argument-type] -- Search's resolve alone
    assert isinstance(read, reads_.Read)

    gated = await gate.gated_fetch(
        search,  # ty: ignore[invalid-argument-type] -- Search's resolve alone
        changer,  # ty: ignore[invalid-argument-type] -- the one tool a change calls
        conversation,
        move,
        gate.changed_card(move, read),
        read,
        None,
    )

    assert not isinstance(gated, str)
    _, served = gated
    (fetched,) = changer.asked()
    assert fetched["spec_id"] == served.spec_id == default_series()
    assert served.part is not None
    assert (served.part.spec_id, served.part.unit_served["source"]) == (SPEC, "default")


async def test_a_place_change_of_a_card_fetched_over_facets_keeps_its_series(
    pg_engine: AsyncEngine,
) -> None:
    """The series' identity binds the facet, so no change resolves it again."""
    app, search, series, _ = _defaulted_app(pg_engine, facets=_PROVENANCE)
    changer = Changer(search=search)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        moved = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", series, UGANDA)
        )
        created = frame_of(moved, "component.created")
        again = await stream_frames(
            client, "/api/studio/turn", change_body(created["component_id"], series, YEARS)
        )

    resolves = [posted["set"]["facets"] for posted in _resolves(search)]
    assert [facets["provenance"] for facets in resolves] == ["provenance/ONEDAC2a"]
    moved_fetch, again_fetch = changer.asked()
    assert [moved_fetch["spec_id"], again_fetch["spec_id"]] == [series, series]
    # The change of years edits the copy the change of places drew, so Uganda stays.
    assert again_fetch["scope"]["entities"]["destination"] == ["dcid:country/UGA"]
    assert again_fetch["scope"]["window"] == {"kind": "range", "start_year": 2010, "end_year": 2024}
    conversation = app.state.studio.store.current(PRINCIPAL, CONVERSATION)
    (link,) = conversation.unit_defaults()[series]
    assert (link["part"], link["facets"]) == (SPEC, _PROVENANCE)
    assert conversation.turns[-1]["money_shown"] == [{"unit": link["unit"], "by_default": False}]
    assert frame_of(again, "component.created")
    record = conversation.turns[-1]
    assert series not in record["user"]
    assert f'"spec_id": "{SPEC}"' in record["user"]


# Stored as `decide` stores a headline with a change: its basis, and the window over it.
_HEADLINE = {
    "type": "stat_card",
    "title": "Aid to Kenya, 2022",
    "select": {"stat_var": "dcid:Aid", "financingRecipient": "country/KEN"},
    "window": {"start": "2021", "end": "2022"},
    "change": {"derivation": "difference", "basis": ["2021", "2022"]},
    "frame_ref": REF,
}


def _fetched_view(recipients: list[str], start: int, end: int) -> dict[str, Any]:
    """Covers `start` to `end`, and declares the recipients' dimension with their kind."""
    return {
        "dimensions": [
            {"name": "stat_var", "values": ["dcid:Aid"], "total_count": 1, "plural": False},
            {
                "name": "financingRecipient",
                "values": list(recipients),
                "total_count": len(recipients),
                "plural": len(recipients) > 1,
            },
            {
                "name": "financingRecipient_party_kind",
                "values": ["party"],
                "total_count": 1,
                "plural": False,
            },
        ],
        "period_grain": "year",
        "coverage": [str(start), str(end)],
        "series_count": len(recipients),
    }


def _held_rows(recipients: list[str], start: int, end: int) -> frame_rows.FrameRows:
    """Each recipient has positive aid at each year."""
    frame = Frame.build(
        role_keys=["financingRecipient", "financingRecipient_party_kind"],
        rows=[
            {
                "stat_var": "dcid:Aid",
                "financingRecipient": recipient,
                "financingRecipient_party_kind": "party",
                "time_period": str(year),
                "value": float(10 * (i + 1) + year - start),
                "unit": "USDollar",
            }
            for i, recipient in enumerate(recipients)
            for year in range(start, end + 1)
        ],
    )
    return frame_rows.FrameRows(frame=FrameColumns(frame), rank_positions=False)


def _rows_at(
    monkeypatch: pytest.MonkeyPatch, held: frame_rows.FrameRows | None
) -> list[dict[str, Any]]:
    """The rows are unread when `held` is None. Returns the pairs read, in order."""
    read: list[dict[str, Any]] = []

    async def rows(ref: Any, query: Any) -> Any:
        read.append(dict(ref))
        if held is None:
            return frame_rows.FrameUnread(reason="failed")
        return frame_rows._placement(held, query=query)

    monkeypatch.setattr(decide, "placement_facts", rows)
    monkeypatch.setattr(charts, "placement_facts", rows)
    return read


# The pair the store has each retrieval a `_DecidedChanger` serves under.
_STORE_CV = "cv_" + "8" * 32


class _DecidedChanger(Changer):
    """`described` is a view, a reply or an exception. Frames are stored under another pair."""

    def __init__(
        self, stored: Mapping[str, Any], described: Any, *, rows: int = 12, period: str = "2022"
    ) -> None:
        super().__init__(rows=rows)
        self.stored = dict(stored)
        self.described = described
        self.title = stored["title"]
        self.type = stored["type"]
        self.period = period

    async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        if tool == "describe_frame":
            self.calls.append({"tool": tool, "args": args})
            if isinstance(self.described, Exception):
                raise self.described
            if "outcome" in self.described:
                return copy.deepcopy(self.described)
            return {"outcome": "ok", "frame_refs": [], "view": copy.deepcopy(self.described)}
        answer = await super().__call__(tool=tool, args=args, **kw)
        if tool == "describe_component":
            answer["component_body"]["stored_intent"] = copy.deepcopy(self.stored)
            if self.stored.get("type") == "stat_card":
                answer["resolved_payload"] = {
                    "component": {"type": "stat_card", "period": self.period}
                }
        if tool == "get_data" and answer.get("outcome") == "ok":
            (ref,) = answer["frame_refs"]
            answer["store_refs"] = [{"spec_id": ref["spec_id"], "content_version": _STORE_CV}]
        return answer

    def written(self) -> list[dict[str, Any]]:
        return [call["args"]["intent"] for call in self.calls if call["tool"] == "write_component"]


_ONE_PERIOD = "The card shows its value with no change: the data covers one period."


@pytest.mark.parametrize(
    ("change", "view", "shown", "window", "fetched"),
    [
        (
            UGANDA,
            _fetched_view(["country/UGA"], 2022, 2022),
            "Uganda",
            {"start": "2021", "end": "2022"},
            (2021, 2022),
        ),
        (
            {"kind": "window", "start_year": 2020, "end_year": 2020},
            _fetched_view(["country/KEN"], 2020, 2020),
            "2020",
            None,
            (2019, 2020),
        ),
    ],
    ids=["places", "years"],
)
async def test_a_headline_moved_where_its_series_lacks_the_basis_lands_with_its_value_alone(
    pg_engine: AsyncEngine,
    change: dict[str, Any],
    view: dict[str, Any],
    shown: str,
    window: dict[str, str] | None,
    fetched: tuple[int, int],
) -> None:
    """The new series starts at the year drawn. A change of places keeps the window, and one of
    years clears it.
    """
    app = _one_year_app(pg_engine, 2022)
    app.state.studio.place_options = Places()
    changer = _DecidedChanger(_HEADLINE, view)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )

    (asked,) = changer.asked()
    start, end = fetched
    assert asked["scope"]["window"] == {"kind": "range", "start_year": start, "end_year": end}
    (written,) = changer.written()
    assert "change" not in written
    assert written.get("window") == window
    recipient = "country/UGA" if change is UGANDA else "country/KEN"
    assert written["select"] == {"stat_var": "dcid:Aid", "financingRecipient": recipient}
    assert "component.created" in [f["event"] for f in frames]
    record = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns[-1]
    assert record["assistant"] == f"The card now shows {shown}. {_ONE_PERIOD}"


_TO_2020 = {"kind": "window", "start_year": 2020, "end_year": 2020}
_TO_2020_CHANGE = WindowChange(kind="window", start_year=2020, end_year=2020)
_SINCE_2015 = {
    **_HEADLINE,
    "window": {"start": "2015", "end": "2022"},
    "change": {"derivation": "difference", "basis": ["2015", "2022"]},
}
_NOT_HELD = (
    "The card shows its value with no change: the data holds no value at one of the "
    "periods it compares."
)
_SINCE_2015_NO_WINDOW = {key: value for key, value in _SINCE_2015.items() if key != "window"}
_WIDE_WINDOW = {**_SINCE_2015, "window": {"start": "2010", "end": "2022"}}
_MIXED_BASIS = {
    **_SINCE_2015_NO_WINDOW,
    "change": {
        "derivation": "difference",
        "basis": ["2015", {"anchor": "latest", "offset": 0}],
    },
}
_LATEST_TWO = [{"anchor": "latest", "offset": -1}, {"anchor": "latest", "offset": 0}]
_FROM_THE_LATEST = {
    **{key: value for key, value in _HEADLINE.items() if key != "window"},
    "change": {"derivation": "difference", "basis": _LATEST_TWO},
}
_LAST_FIVE = {
    **_HEADLINE,
    "window": {"start": {"anchor": "latest", "offset": -4}, "end": _LATEST_TWO[1]},
    "change": {
        "derivation": "difference",
        "basis": [_LATEST_TWO[1] | {"offset": -4}, _LATEST_TWO[1]],
    },
}


def _moved_headline(
    stored: Mapping[str, Any], change: Mapping[str, Any], years: tuple[int, int]
) -> tuple[_DecidedChanger, list[str]]:
    places = ["country/UGA"] if change is UGANDA else ["country/KEN"]
    return _DecidedChanger(stored, _fetched_view(places, *years)), places


@pytest.mark.parametrize(
    ("stored", "change", "years", "change_written", "window", "reply", "covered"),
    [
        pytest.param(
            _HEADLINE,
            UGANDA,
            (2021, 2022),
            _HEADLINE["change"],
            _HEADLINE["window"],
            "The card now shows Uganda.",
            None,
            id="places",
        ),
        pytest.param(
            _HEADLINE,
            _TO_2020,
            (2019, 2020),
            {"derivation": "difference", "basis": ["2019", "2020"]},
            {"start": "2019", "end": "2020"},
            "The card now shows 2020.",
            None,
            id="years",
        ),
        pytest.param(
            _SINCE_2015,
            _TO_2020,
            (2015, 2020),
            {"derivation": "difference", "basis": ["2015", "2020"]},
            {"start": "2015", "end": "2020"},
            "The card now shows 2020.",
            None,
            id="years-since-2015",
        ),
        pytest.param(
            _SINCE_2015,
            {"kind": "window", "start_year": 2014, "end_year": 2014},
            (2013, 2014),
            {"derivation": "difference", "basis": ["2013", "2014"]},
            {"start": "2013", "end": "2014"},
            "The card now shows 2014.",
            None,
            id="years-before-2015",
        ),
        pytest.param(
            _SINCE_2015_NO_WINDOW,
            UGANDA,
            (2015, 2022),
            _SINCE_2015["change"],
            None,
            "The card now shows Uganda.",
            None,
            id="places-since-2015-no-window",
        ),
        pytest.param(
            _SINCE_2015_NO_WINDOW,
            UGANDA,
            (2015, 2022),
            None,
            None,
            f"The card now shows Uganda. {_NOT_HELD}",
            (2016, 2022),
            id="places-since-2015-start-missing",
        ),
        pytest.param(
            _FROM_THE_LATEST,
            UGANDA,
            (2021, 2022),
            _FROM_THE_LATEST["change"],
            None,
            "The card now shows Uganda.",
            None,
            id="places-from-the-latest",
        ),
        pytest.param(
            _FROM_THE_LATEST,
            _TO_2020,
            (2019, 2020),
            _FROM_THE_LATEST["change"],
            None,
            "The card now shows 2020.",
            None,
            id="years-from-the-latest",
        ),
        pytest.param(
            _LAST_FIVE,
            _TO_2020,
            (2016, 2020),
            _LAST_FIVE["change"],
            _LAST_FIVE["window"],
            "The card now shows 2020.",
            None,
            id="years-last-five",
        ),
    ],
)
async def test_a_headline_moved_fetches_the_periods_its_change_compares(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    stored: dict[str, Any],
    change: dict[str, Any],
    years: tuple[int, int],
    change_written: dict[str, Any],
    window: dict[str, Any] | None,
    reply: str,
    covered: tuple[int, int] | None,
) -> None:
    """A change of places fetches from the first period the card's change compares.

    A change of years fetches from the year before, unless the card's change starts earlier ("since
    2015") or counts from the latest.
    """
    app = _one_year_app(pg_engine, 2022)
    app.state.studio.place_options = Places()
    changer, places = _moved_headline(stored, change, covered or years)
    _rows_at(monkeypatch, _held_rows(places, *(covered or years)))
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )

    (fetched,) = changer.asked()
    start, end = years
    assert fetched["scope"]["window"] == {"kind": "range", "start_year": start, "end_year": end}
    (written,) = changer.written()
    assert written.get("change") == change_written
    assert written.get("window") == window
    assert written["select"] == {"stat_var": "dcid:Aid", "financingRecipient": places[0]}
    assert "component.created" in [f["event"] for f in frames]
    record = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns[-1]
    assert record["assistant"] == reply


@pytest.mark.parametrize(
    ("stored", "change", "years", "covered", "kept", "reply"),
    [
        pytest.param(
            _HEADLINE, UGANDA, (2021, 2022), None, True, "The card now shows Uganda.", id="places"
        ),
        pytest.param(
            _HEADLINE,
            _TO_2020,
            (2019, 2020),
            None,
            False,
            "The card now shows 2020. The card shows its value with no change: the "
            "data could not be read just now to check it.",
            id="years",
        ),
        pytest.param(
            _SINCE_2015_NO_WINDOW,
            UGANDA,
            (2015, 2022),
            None,
            True,
            "The card now shows Uganda.",
            id="places-since-2015-no-window",
        ),
        pytest.param(
            _SINCE_2015_NO_WINDOW,
            UGANDA,
            (2015, 2022),
            (2016, 2022),
            False,
            f"The card now shows Uganda. {_NOT_HELD}",
            id="places-since-2015-start-missing",
        ),
        pytest.param(
            _WIDE_WINDOW,
            UGANDA,
            (2010, 2022),
            (2012, 2022),
            True,
            "The card now shows Uganda.",
            id="places-wide-window",
        ),
        pytest.param(
            _MIXED_BASIS,
            UGANDA,
            (2015, 2022),
            (2016, 2022),
            False,
            f"The card now shows Uganda. {_NOT_HELD}",
            id="places-mixed-basis-start-missing",
        ),
    ],
)
async def test_a_headline_moved_over_unread_rows_keeps_only_the_change_it_held(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    stored: dict[str, Any],
    change: dict[str, Any],
    years: tuple[int, int],
    covered: tuple[int, int] | None,
    kept: bool,
    reply: str,
) -> None:
    """The same year keeps the stored change, which was checked when written.

    A change of years cannot check a new one, so the value lands alone.
    """
    app = _one_year_app(pg_engine, 2022)
    app.state.studio.place_options = Places()
    changer, _ = _moved_headline(stored, change, covered or years)
    _rows_at(monkeypatch, None)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        await stream_frames(client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change))

    (fetched,) = changer.asked()
    start, end = years
    assert fetched["scope"]["window"] == {"kind": "range", "start_year": start, "end_year": end}
    (written,) = changer.written()
    assert written.get("change") == (stored["change"] if kept else None)
    record = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns[-1]
    assert record["assistant"] == reply


def _rows_by(years: Mapping[str, tuple[int, int]]) -> frame_rows.FrameRows:
    """Each has positive aid over the years given for it."""
    frame = Frame.build(
        role_keys=["financingRecipient", "financingRecipient_party_kind"],
        rows=[
            {
                "stat_var": "dcid:Aid",
                "financingRecipient": recipient,
                "financingRecipient_party_kind": "party",
                "time_period": str(year),
                "value": float(10 + year - start),
                "unit": "USDollar",
            }
            for recipient, (start, end) in years.items()
            for year in range(start, end + 1)
        ],
    )
    return frame_rows.FrameRows(frame=FrameColumns(frame), rank_positions=False)


class _DrawingChanger(_DecidedChanger):
    """Draws `latest`, inside its intent's window if any. `None` states no period."""

    def __init__(self, stored: Mapping[str, Any], described: Any, *, latest: int | None) -> None:
        super().__init__(stored, described)
        self.latest = latest

    async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        answer = await super().__call__(tool=tool, args=args, **kw)
        if tool == "write_component":
            drawn = answer["component"]["payload"]["component"]
            if self.latest is None:
                del drawn["period"]
                return answer
            end = (args["intent"].get("window") or {}).get("end")
            drawn["period"] = str(min(int(end), self.latest) if end is not None else self.latest)
        return answer


@pytest.mark.parametrize(
    ("change", "covered", "held", "latest"),
    [
        pytest.param(
            _TO_2020, (2019, 2019), {"country/KEN": (2019, 2019)}, 2019, id="years-coverage"
        ),
        pytest.param(
            UGANDA, (2021, 2021), {"country/UGA": (2021, 2021)}, 2021, id="places-coverage"
        ),
        pytest.param(
            _TO_2020,
            (2019, 2020),
            {"country/KEN": (2019, 2019), "country/UGA": (2019, 2020)},
            2019,
            id="years-two-series",
        ),
        pytest.param(
            UGANDA,
            (2021, 2022),
            {"country/UGA": (2021, 2021), "country/KEN": (2021, 2022)},
            2021,
            id="places-two-series",
        ),
        pytest.param(
            UGANDA, (2021, 2022), {"country/UGA": (2021, 2022)}, None, id="places-no-period"
        ),
    ],
)
async def test_a_headline_moved_to_a_year_its_series_lacks_is_left_unchanged(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, Any],
    covered: tuple[int, int],
    held: dict[str, tuple[int, int]],
    latest: int | None,
) -> None:
    """The fetch starts a year early, so the card would draw that year under the asked one's title."""
    app = _one_year_app(pg_engine, 2022)
    app.state.studio.place_options = Places()
    changer = _DrawingChanger(_HEADLINE, _fetched_view(list(held), *covered), latest=latest)
    _rows_at(monkeypatch, _rows_by(held))
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )

    assert len(changer.written()) == (latest is None or covered[1] > latest)
    assert "component.created" not in [f["event"] for f in frames]
    steps = [f for f in frames if f["event"] == "activity.step"]
    assert (steps[-1]["step_id"], steps[-1]["status"]) == ("u3", "failed")
    assert frame_of(frames, "message.complete")["text"] == (
        "The card is unchanged. The data holds no figures for that choice."
    )
    blocks = app.state.studio.store.current(PRINCIPAL, CONVERSATION).composition.blocks
    assert [b.component_id for b in blocks] == ["cmp_01unit0001"]


async def test_a_headline_moved_again_lists_places_at_the_year_it_draws(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stored scope is the widened 2019 to 2020, and the card draws 2020."""
    app = _one_year_app(pg_engine, 2022)
    door = _Asked()
    app.state.studio.place_options = door
    changer = _DecidedChanger(_HEADLINE, _fetched_view(["country/KEN"], 2019, 2020))
    _rows_at(monkeypatch, _held_rows(["country/KEN", "country/UGA"], 2019, 2020))
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        moved = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, _TO_2020)
        )
        created = frame_of(moved, "component.created")
        (written,) = changer.written()
        changer.stored = copy.deepcopy(written)
        changer.described = _fetched_view(["country/UGA"], 2019, 2020)
        picker = await client.get(
            "/api/studio/places",
            params=_places_query(component_id=created["component_id"]),
            headers=AUTH,
        )
        again = await stream_frames(
            client, "/api/studio/turn", change_body(created["component_id"], SPEC, UGANDA)
        )

    assert picker.status_code == 200
    one_year = {"kind": "range", "from": 2020, "to": 2020}
    assert [identity.get("window") for identity in door.identities] == [one_year] * 2
    assert [fetched["scope"]["window"] for fetched in changer.asked()] == [
        {"kind": "range", "start_year": 2019, "end_year": 2020}
    ] * 2
    assert "component.created" in [f["event"] for f in again]
    assert changer.written()[-1]["change"] == written["change"]


def _key_number_move(change: Any) -> ChangeMove:
    move = change_move("Aid to Kenya, 2022", change)
    return replace(move, card=replace(move.card, single=True, drawn_year=2022))


@pytest.mark.parametrize(
    ("drawn", "start"), [(None, 2020), ("2022", 2019)], ids=["one-year", "widened"]
)
async def test_a_widened_fetch_of_a_part_refused_a_default_asks_the_same_unit(
    drawn: str | None, start: int
) -> None:
    """An earlier turn decided the part `default_refused`."""
    part = spec_block()
    conversation = ConversationState(conversation_id="c1")
    decision = decided(None, source="default_refused", reason="covered one period")
    conversation.turns = [
        {"specs": {SPEC: part}, "price_decisions": {part_identity(part, SPEC): decision}}
    ]
    move, _ = reads_.basis_move(
        _key_number_move(_TO_2020_CHANGE), _HEADLINE, conversation, drawn=drawn
    )
    window = {"kind": "range", "start_year": start, "end_year": 2020}
    assert isinstance(move, ChangeMove)
    assert move.edit.body()["set"]["window"] == {"kind": "range", "from": start, "to": 2020}
    search = Search()
    changer = Changer(search=search)
    read = await gate.read_change(search, move, conversation)
    assert isinstance(read, reads_.Read)

    gated = await gate.gated_fetch(
        search,
        changer,  # ty: ignore[invalid-argument-type] -- the one tool a change calls
        conversation,
        move,
        gate.changed_card(move, read),
        read,
        None,
    )

    assert not isinstance(gated, str)
    _, served = gated
    assert served.part is None
    (fetched,) = changer.asked()
    assert fetched == {"spec_id": SPEC, "stat_vars": "sum", "scope": {"window": window}}


_FAR_BACK = {
    **_HEADLINE,
    "change": {"derivation": "difference", "basis": [_LATEST_TWO[1] | {"offset": -9999}]},
}


@pytest.mark.parametrize(
    ("stored", "card", "drawn", "linked", "start"),
    [
        pytest.param(_HEADLINE, {}, "2022", None, 2019, id="year"),
        pytest.param(_FAR_BACK, {}, "2022", None, 1978, id="offset-past-the-data"),
        pytest.param(_HEADLINE, {}, "2022-06", None, None, id="month"),
        pytest.param(_HEADLINE, {}, None, None, None, id="no-period-read"),
        pytest.param(_HEADLINE, {"total": _SUMMED_CARD}, "2022", None, None, id="sum"),
        pytest.param(
            _HEADLINE,
            {"facets": {"provenance": "provenance/ONEDAC2a"}},
            "2022",
            {},
            None,
            id="default-binds-fewer-facets",
        ),
        pytest.param(
            _HEADLINE,
            {"facets": {"provenance": "provenance/ONEDAC2a"}},
            "2022",
            _PROVENANCE,
            2019,
            id="default-binds-every-facet",
        ),
    ],
)
def test_a_key_numbers_fetch_widens_only_at_a_year_it_can_bound(
    monkeypatch: pytest.MonkeyPatch,
    stored: dict[str, Any],
    card: dict[str, Any],
    drawn: str | None,
    linked: dict[str, Any] | None,
    start: int | None,
) -> None:
    """The data starts in 1978. A month, an unread period, a sum or a looser default does not widen."""
    if linked is not None:
        unit = UnitChoice(currency="USD", prices="current")
        monkeypatch.setattr(
            reads_, "default_of", lambda *_: ({"part": SPEC, "facets": linked}, {}, unit)
        )
    move = _key_number_move(_TO_2020_CHANGE)
    move = replace(move, card=replace(move.card, **card))
    conversation = ConversationState(conversation_id="c1")

    moved, drawn_at = reads_.basis_move(move, stored, conversation, drawn=drawn)

    if start is None:
        assert (moved, drawn_at) == (move, None)
    else:
        assert isinstance(moved, ChangeMove)
        assert moved.edit.body()["set"]["window"] == {"kind": "range", "from": start, "to": 2020}
        assert drawn_at == 2020


@pytest.mark.parametrize("read", [True, False], ids=["rows-read", "rows-unread"])
async def test_a_unit_change_keeps_a_headlines_change_over_the_periods_it_keeps(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    read: bool,
) -> None:
    """Unread rows keep the change too, with a WARNING, since it was checked when written."""
    app = _one_year_app(pg_engine, 2022)
    changer = _DecidedChanger(_HEADLINE, _fetched_view(["country/KEN"], 2015, 2022))
    pairs = _rows_at(monkeypatch, _held_rows(["country/KEN"], 2015, 2022) if read else None)
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        created = frame_of(first, "component.created")
        app.state.studio.recorder._executor = changer
        pairs.clear()
        with caplog.at_level(logging.WARNING, logger="harness.studio.edit.decide"):
            frames = await stream_frames(
                client,
                "/api/studio/turn",
                apply_body("cmp_01unit0001", created["unit_change"]["spec_id"], CONSTANT_2023),
            )

    (written,) = changer.written()
    assert written["change"] == _HEADLINE["change"]
    assert written["window"] == _HEADLINE["window"]
    assert "component.created" in [f["event"] for f in frames]
    record = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns[-1]
    assert record["assistant"] == "The card now shows constant 2023 US dollars."
    (fetched,) = changer.asked()
    drawn = written["frame_ref"]
    assert pairs and {(p["spec_id"], p["content_version"]) for p in pairs} == {
        (drawn["spec_id"], _STORE_CV)
    }
    assert fetched["spec_id"] != SPEC
    unread = [r for r in caplog.records if "were unread" in r.getMessage()]
    assert bool(unread) is not read


# Ranked at 2022 as `decide` ranks a bar at a period.
_LISTED_BAR = {
    "type": "bar_chart",
    "title": "Aid to Kenya and Uganda, 2022",
    "select": {"stat_var": "dcid:Aid", "financingRecipient": ["country/KEN", "country/UGA"]},
    "window": {"start": "2022", "end": "2022"},
    "order": {"by": "value", "direction": "descending", "period": "2022"},
    "frame_ref": REF,
}


def _listed_bar_app(pg_engine: AsyncEngine) -> Any:
    view = {
        "outcome": "ok",
        "frame_refs": [],
        "view": _fetched_view(["country/KEN", "country/UGA"], 2022, 2022),
    }
    return build_app(
        search_call("aid from France to Kenya"),
        fetch_call(SPEC, stat_vars="sum"),
        make_charts_call(
            chart(
                frame_id_for(REF),
                type_="bar_chart",
                title=TITLE,
                select=_LISTED_BAR["select"],
            )
        ),
        text_part("Here is the card."),
        resolver=Answers(),
        executor=ScriptedExecutor(
            [
                {"outcome": "ok", "frame_refs": [REF], "summary": "fetched"},
                view,
                written_component("cmp_01unit0001", REF, _LISTED_BAR["title"], (2022, 2022)),
            ]
        ),
        tool_surface=Search(),  # ty: ignore[invalid-argument-type] -- the one tool a change reads
        engine=pg_engine,
    )


@pytest.mark.parametrize(
    ("direction", "change", "view", "window", "order"),
    [
        pytest.param(
            "ascending",
            UGANDA,
            _fetched_view(["country/UGA"], 2022, 2022),
            _LISTED_BAR["window"],
            {"by": "value", "direction": "descending"},
            id="places-ascending",
        ),
        pytest.param(
            "descending",
            UGANDA,
            _fetched_view(["country/UGA"], 2022, 2022),
            _LISTED_BAR["window"],
            {"by": "value", "direction": "descending"},
            id="places-descending",
        ),
        pytest.param(
            "ascending",
            {"kind": "window", "start_year": 2020, "end_year": 2020},
            _fetched_view(["country/KEN", "country/UGA"], 2020, 2020),
            None,
            {"by": "value", "direction": "ascending"},
            id="years",
        ),
    ],
)
async def test_a_listed_bar_changed_orders_as_a_create_of_its_members(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    direction: str,
    change: dict[str, Any],
    view: dict[str, Any],
    window: dict[str, str] | None,
    order: dict[str, str],
) -> None:
    """Largest first, even on an ascending bar. A change of years keeps the bar's direction."""
    app = _listed_bar_app(pg_engine)
    app.state.studio.place_options = Places()
    stored = {**_LISTED_BAR, "order": {**_LISTED_BAR["order"], "direction": direction}}
    changer = _DecidedChanger(stored, view)
    _rows_at(monkeypatch, _held_rows(["country/KEN", "country/UGA"], 2020, 2022))
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change)
        )

    assert frame_of(first, "component.created")["card_changes"]["window"]["single"] is True
    assert "component.created" in [f["event"] for f in frames]
    (written,) = changer.written()
    assert written["order"] == order
    assert written.get("window") == window


_DESCRIBE_REFUSED = {
    "outcome": "refusal",
    "refusal": {
        "code": "frame_unknown",
        "origin": "harness",
        "retry_mode": "do_not_retry",
        "message": "no such frame",
    },
}


@pytest.mark.parametrize(
    ("described", "sentence"),
    [
        pytest.param(
            _DESCRIBE_REFUSED, classed_sentence("frame_unknown", "do_not_retry"), id="refused"
        ),
        pytest.param(
            httpx2.ConnectError("the description's call failed in transport"),
            classed_sentence("transient_unavailable", "retry_after_delay"),
            id="transient",
        ),
        pytest.param({"outcome": "ok", "frame_refs": []}, failure_detail({}), id="empty"),
    ],
)
async def test_a_change_whose_new_frame_cannot_be_described_leaves_the_card(
    pg_engine: AsyncEngine, caplog: pytest.LogCaptureFixture, described: Any, sentence: str
) -> None:
    """The change ends at the redraw, before any write."""
    app = _one_year_app(pg_engine, 2022)
    app.state.studio.place_options = Places()
    changer = _DecidedChanger(_HEADLINE, described)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        with caplog.at_level(logging.WARNING, logger="harness.studio.edit.decide"):
            frames = await stream_frames(
                client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
            )

    assert changer.written() == []
    steps = [f for f in frames if f["event"] == "activity.step"]
    assert (steps[-1]["step_id"], steps[-1]["status"]) == ("u3", "failed")
    assert frame_of(frames, "message.complete")["text"] == f"The card is unchanged. {sentence}"
    assert any(
        "has no view" in r.getMessage() and "cmp_01unit0001" in r.getMessage()
        for r in caplog.records
    )


_BY_LABEL = {"by": "label", "direction": "ascending"}


@pytest.mark.parametrize(
    ("order", "window", "start", "written_order"),
    [
        pytest.param(_BY_LABEL, None, 2010, _BY_LABEL, id="as-stored"),
        pytest.param(
            {**_BY_LABEL, "period": "2019"},
            None,
            2010,
            {**_BY_LABEL, "period": "2019"},
            id="period-held",
        ),
        pytest.param({**_BY_LABEL, "period": "2019"}, None, 2020, _BY_LABEL, id="period-not-held"),
        pytest.param(
            {**_BY_LABEL, "period": "2019"},
            {"start": "2015", "end": "2020"},
            2010,
            _BY_LABEL,
            id="stored-window-moved",
        ),
    ],
)
async def test_a_change_keeps_an_order_by_label(
    pg_engine: AsyncEngine,
    order: dict[str, str],
    window: dict[str, str] | None,
    start: int,
    written_order: dict[str, str],
) -> None:
    """`decide` cannot state an order by label, so it is written as stored."""
    app = _changes_app(pg_engine)
    stored = {
        "type": "line_chart",
        "title": TITLE,
        "select": {"stat_var": "dcid:Aid", "financingRecipient": "country/KEN"},
        "order": order,
        "frame_ref": REF,
        **({"window": window} if window else {}),
    }
    changer = _DecidedChanger(stored, _fetched_view(["country/KEN"], start, 2024))
    change = {"kind": "window", "start_year": start, "end_year": 2024}
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        await stream_frames(client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, change))

    (written,) = changer.written()
    assert written["order"] == written_order


class _EverySeriesSumChanger(_SummedChanger):
    """Each sum's view covers 2010 to 2024."""

    async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        answer = await super().__call__(tool=tool, args=args, **kw)
        if tool == "describe_component":
            answer["component_body"]["stored_intent"]["select"] = {}
        if tool == "describe_frame" and args["frame_ref"]["spec_id"].startswith("ops_"):
            answer["view"] |= {"period_grain": "year", "coverage": ["2010", "2024"]}
        return answer


async def test_a_changed_sum_reads_its_rows_at_the_sums_own_pair(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No other change of a card on a sum reads a sum's rows."""
    surface = _SummingSearch()
    app, provenance = _summed_app(pg_engine, monkeypatch, surface)
    changer = _EverySeriesSumChanger(provenance)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        pairs = _rows_at(monkeypatch, None)
        await stream_frames(client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS))

    (write,) = [
        call["args"]["intent"] for call in changer.calls if call["tool"] == "write_component"
    ]
    drawn = write["frame_ref"]
    assert drawn["spec_id"].startswith("ops_")
    assert pairs
    assert {(p["spec_id"], p["content_version"]) for p in pairs} == {
        (drawn["spec_id"], drawn["content_version"])
    }


async def test_a_places_change_over_years_lacking_the_basis_drops_its_change(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The frame covers 2022 to 2023, and the change compares 2021 with 2022."""
    app = _one_year_app(pg_engine, 2022)
    app.state.studio.place_options = Places()
    changer = _DecidedChanger(_HEADLINE, _fetched_view(["country/UGA"], 2022, 2023))
    _rows_at(monkeypatch, None)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        await stream_frames(client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA))

    (written,) = changer.written()
    assert "change" not in written
    record = app.state.studio.store.current(PRINCIPAL, CONVERSATION).turns[-1]
    assert record["assistant"] == f"The card now shows Uganda. {_NOT_HELD}"


async def test_a_card_stored_with_no_type_is_left_unchanged(pg_engine: AsyncEngine) -> None:
    """A card is redrawn as a create of its stored chart, which has to name its type."""
    app = _one_year_app(pg_engine, 2022)
    app.state.studio.place_options = Places()
    changer = _DecidedChanger(_HEADLINE, _fetched_view(["country/UGA"], 2022, 2022))
    changer.stored.pop("type")
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, UGANDA)
        )

    assert changer.asked() == []
    assert changer.written() == []
    steps = [f for f in frames if f["event"] == "activity.step"]
    assert (steps[-1]["step_id"], steps[-1]["status"]) == ("u1", "failed")
    assert frame_of(frames, "message.complete")["text"] == (
        "The card is unchanged. The card's stored chart names no type it can be drawn again as."
    )


_EVERY_SERIES = {"type": "line_chart", "title": TITLE, "select": {}, "frame_ref": REF}
_KENYA_TABLE = {
    "type": "table",
    "title": TITLE,
    "select": {"stat_var": "dcid:Aid", "financingRecipient": "country/KEN"},
    "frame_ref": REF,
}


@pytest.mark.parametrize(
    ("stored", "listed", "sentence"),
    [
        pytest.param(
            _EVERY_SERIES,
            3,
            failure_cause(HarnessCode.SELECT_INVALID),
            id="no-covering-select-reads-its-cause",
        ),
        pytest.param(
            _KENYA_TABLE,
            1,
            "This table would hold 15 rows, more than the 10 it shows, so name fewer "
            "members or a shorter period.",
            id="table-rows-read-a-shorter-period",
        ),
    ],
)
async def test_a_change_decide_refuses_reads_its_codes_sentence(
    pg_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    stored: dict[str, Any],
    listed: int,
    sentence: str,
) -> None:
    """Edit Card's advice to name places is no help here. Its advice to shorten the period is."""
    admit(monkeypatch, replace(LIMITS, table_rows=10))
    _rows_at(monkeypatch, _held_rows(["country/KEN"], 2010, 2024))
    app = _changes_app(pg_engine)
    view = _fetched_view(["country/KEN"], 2010, 2024)
    for dimension in view["dimensions"]:
        dimension["total_count"] = listed
    changer = _DecidedChanger(stored, view)
    async with app_client(app) as client:
        await stream_frames(client, "/api/studio/turn", studio_turn_body("France's aid to Kenya"))
        app.state.studio.recorder._executor = changer
        frames = await stream_frames(
            client, "/api/studio/turn", change_body("cmp_01unit0001", SPEC, YEARS)
        )

    assert changer.written() == []
    assert frame_of(frames, "message.complete")["text"] == f"The card is unchanged. {sentence}"


def _card_on(ref: Mapping[str, str], component_id: str) -> list[dict[str, Any]]:
    return [
        {"outcome": "ok", "frame_refs": [dict(ref)], "summary": "fetched"},
        VIEW,
        written_component(component_id, ref, "Aid"),
    ]


def _chart_on(ref: Mapping[str, str]) -> Any:
    return make_charts_call(chart(frame_id_for(dict(ref)), type_=TYPE, title="Aid"))


async def _count_chip(pg_engine: AsyncEngine) -> tuple[list[dict[str, Any]], str]:
    """To net disbursements. Returns the frames of its turn and the net spec_id."""
    net_ref = {"spec_id": FRANCE_KENYA_NET, "content_version": "cv_" + "5" * 32}
    search = Search()
    search.search.hold(
        StubDataset(
            part=search.part_for({}, FRANCE_KENYA_NET),
            definition=identity_v2.made(),
        )
    )
    gross = spec_part(measure="gross disbursements")
    gross["alternatives"].append(
        {
            "relation": "measure",
            "axis": "what",
            "label": "net disbursements",
            "dataset": {"id": FRANCE_KENYA_NET, "href": f"/v2/datasets/{FRANCE_KENYA_NET}"},
        }
    )
    app = build_app(
        *first_turn(),
        _chart_on(net_ref),
        text_part("Net, it was less."),
        resolver=Answers(answer(gross), search=search),
        executor=ScriptedExecutor([*first_turn_results(), *_card_on(net_ref, "cmp_01unit0002")]),
        definition_surface=search,  # ty: ignore[invalid-argument-type] -- the one tool read
        engine=pg_engine,
    )
    # The chip's fetch describes the net count through the process's dfo-apis client.
    async with serving_apis(search.search), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        (chip,) = frame_of(first, "suggestions")["items"]
        applied = await stream_frames(client, "/api/studio/turn", chip_body(chip))
    assert chip["option_id"] == FRANCE_KENYA_NET
    assert frame_of(first, "component.created")["unit_change"]["spec_id"] == SPEC
    return applied, FRANCE_KENYA_NET


async def _scope_chip(pg_engine: AsyncEngine) -> tuple[list[dict[str, Any]], str]:
    """To CRS 120 and 130. Returns the frames of its turn and the switched spec_id."""
    scope = _hashed_scope()
    pin = scope["compiled"]["spec_id"]
    switched_id, _ = _switched_answer(scope)
    first_ref = {"spec_id": pin, "content_version": "cv_" + "6" * 32}
    switched_ref = {"spec_id": switched_id, "content_version": "cv_" + "7" * 32}
    base, switched = switch_datasets(scope)
    search = SearchStub(
        (
            base,
            replace(
                switched,
                part=in_units(switched.part),
                currencies=(usd_currency(switched.id),),
            ),
        )
    )
    app = build_app(
        search_call("health aid"),
        fetch_call(pin, stat_vars="sum"),
        _chart_on(first_ref),
        text_part("Health aid to Africa was this much."),
        _chart_on(switched_ref),
        text_part("Now with population."),
        resolver=Answers(answer(in_units(base.part))),
        executor=ScriptedExecutor(
            [*_card_on(first_ref, "cmp_01chip0001"), *_card_on(switched_ref, "cmp_01chip0002")]
        ),
        definition_surface=DataMcpDefinitions(search=search),
        engine=pg_engine,
    )
    async with serving_apis(search), app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("health aid to Africa")
        )
        (chip,) = [
            c for c in frame_of(first, "suggestions")["items"] if c["option_id"] == "sector:120+130"
        ]
        applied = await stream_frames(client, "/api/studio/turn", chip_body(chip))
    assert frame_of(first, "component.created")["unit_change"]["spec_id"] == pin
    return applied, switched_id


async def _search_seed(pg_engine: AsyncEngine) -> tuple[list[dict[str, Any]], str]:
    """Returns the turn's frames and the seed's spec_id."""
    block = spec_block()
    held = Search().search.datasets[SPEC]
    app = build_app(
        fetch_call(SPEC, stat_vars="sum"),
        _chart_on(REF),
        text_part("Here is the card."),
        executor=ScriptedExecutor(_card_on(REF, "cmp_01seed0001")),
        served=[held],
        engine=pg_engine,
    )
    body = {
        **studio_turn_body("France's aid to Kenya"),
        "seed_spec": [{"dataset": {"id": block["spec_id"]}, "steps": []}],
    }
    async with app_client(app) as client:
        frames = await stream_frames(client, "/api/studio/turn", body)
    # The page matches on this name (docs/studio-contract-v1.md).
    running = [f for f in frames if f.get("tool") and f["status"] == "running"]
    assert running[0]["tool"] == "fetch"
    return frames, SPEC


@pytest.mark.parametrize("opening", [_count_chip, _scope_chip, _search_seed])
async def test_a_card_drawn_on_a_chips_or_seeds_dataset_offers_its_units(
    pg_engine: AsyncEngine, opening: Any
) -> None:
    """The `seed` node stores these datasets, which the agent never searched."""
    frames, spec_id = await opening(pg_engine)

    created = frame_of(frames, "component.created")
    assert created["provenance"]["inputs"][0]["spec_id"] == spec_id
    assert created["unit_change"]["spec_id"] == spec_id
    assert created["unit_change"]["offer"]["start"] == _CURRENT


# Recorded route 4 answer with one definite CRS part.
_V2_DRAWN_PART: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "answers_v2"
        / "answer-definite-fetch.exchanges_0_response_json.json"
    ).read_text()
)["parts"][0]


class _DrawnSearch:
    """Each call is answered with the recorded part, describing the dataset `stored`."""

    def __init__(self, stored: str) -> None:
        self.stored = stored
        self.posted: list[dict[str, Any]] = []

    async def call_tool(self, *, op: str, arguments: Any, on_progress: Any = None) -> Any:
        del op, on_progress
        self.posted.append(dict(arguments))
        part = {**_V2_DRAWN_PART, "dataset": {"id": self.stored}}
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [part]}})


async def test_a_changed_cards_retrieval_is_read_as_the_dataset_route_5_stored() -> None:
    """It is read by its id, with no edit."""
    drawn = "spec_" + "d" * 32
    search = _DrawnSearch(drawn)

    read = await reads_.drawn_readings(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        spec_id=drawn,
        origin={"spec_id": _V2_DRAWN_PART["dataset"]["id"]},
        reading=lambda: None,
        variable="ODA",
    )

    assert search.posted == [{"spec_id": drawn}]
    assert read is not None
    readings, block = read
    assert block["spec_id"] == drawn
    assert [reading["spec_id"] for reading in readings] == [drawn]


async def test_a_changed_cards_retrieval_another_dataset_answers_records_no_reading() -> None:
    search = _DrawnSearch("spec_" + "e" * 32)

    read = await reads_.drawn_readings(
        search,  # ty: ignore[invalid-argument-type] -- a stub of the one tool read
        spec_id="spec_" + "d" * 32,
        origin={"spec_id": _V2_DRAWN_PART["dataset"]["id"]},
        reading=lambda: None,
        variable="ODA",
    )

    assert read is None


async def test_a_unit_change_of_a_card_drawing_an_unrecorded_copy_reads_its_definition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It is read from route 6, and its places are put onto the spec in the new unit."""
    copy_id = "spec_" + "7" * 32
    definition = identity_v2.made(
        roles={"provider": ["country/DEU"], "recipient": ["country/UGA"]},
        window={"kind": "range", "from": 2018, "to": 2022},
    )
    served: list[str] = []

    async def stored_definition(dataset_id: str) -> dict[str, Any]:
        served.append(dataset_id)
        return dict(definition)

    async def resubmit_unit(*_: Any, **__: Any) -> UnitResubmitted:
        return UnitResubmitted(spec_id="spec_" + "8" * 32, part={}, spec={})

    async def no_currencies(_: str) -> None:
        return None

    monkeypatch.setattr(gate, "stored_definition", stored_definition)
    monkeypatch.setattr(gate, "resubmit_unit", resubmit_unit)
    monkeypatch.setattr(gate, "read_currency_offer", no_currencies)
    monkeypatch.setattr(gate, "unit_words", lambda *_: "Current US dollars")
    move = SimpleNamespace(
        card=SimpleNamespace(dataset_id=copy_id, facets=None),
        unit=UnitChoice(currency="USD", prices="current"),
        offer=None,
        reading=None,
        block={"spec_id": SPEC},
        title="Aid to Uganda",
    )
    conversation = SimpleNamespace(
        held_definition=lambda _: None,
        held_currencies=dict,
        turn=SimpleNamespace(currencies={}),
    )

    read = await gate.read_change(None, move, conversation)  # ty: ignore[invalid-argument-type] -- the members read_change reads

    assert served == [copy_id]
    assert isinstance(read, reads_.Read)
    assert read.edit == {"set": {"roles": definition["roles"], "window": definition["window"]}}


@pytest.mark.parametrize(
    ("edit", "reused"),
    [
        ({"set": {"roles": {"recipient": ["country/UGA"]}}}, True),
        ({"set": {"roles": {"recipient": ["country/UGA"]}, "unit": {"currency": "EUR"}}}, False),
    ],
    ids=["places-only", "another-unit"],
)
def test_a_copy_stored_for_a_places_edit_gives_its_years_with_no_definition_on_record(
    edit: dict[str, Any], reused: bool
) -> None:
    """No second edit is posted for the years."""
    stored = identity_v2.made(roles={"provider": ["country/DEU"], "recipient": ["country/UGA"]})
    copy = WindowedPin(spec_id="spec_" + "1" * 32, identity=stored, windowed_from=SPEC, block={})
    places = {"origin": ["country/DEU"], "destination": ["country/UGA"]}

    assert (reads_._placed_copy(copy, edit, SPEC, places) is copy) is reused
