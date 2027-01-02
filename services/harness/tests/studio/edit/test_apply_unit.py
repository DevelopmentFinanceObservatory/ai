"""A card's unit change through `POST /api/studio/turn` with `apply_unit`.

The first turn searches France's aid to Kenya, a spec Search converts into US
dollars at current prices or at a base year from 2000 to 2023, fetches it and
draws one card on the retrieval's frame. A later `apply_unit` re-reads the spec
in the chosen unit through Search, fetches it with the card's frame arguments
and redraws the card in its slot, with no model call.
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
    """The card's frame offers its units, and a state read gives its stored
    card the same `unit_change`, with no `replaces`."""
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
        # As a card drawn on a plan step's frame stores it.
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
    # The frame is fetched as the card's was: a plain read of the version.
    assert calls[1]["args"] == {"spec_id": new_spec}
    assert calls[3]["args"]["intent"]["frame_ref"] == _new_ref(new_spec)
    assert calls[3]["args"]["intent"]["title"] == "France's aid to Kenya, constant 2023 US dollars"
    assert search.posted[0] == {"base": SPEC, "set": {"unit": CONSTANT_2023}}

    created = frame_of(frames, "component.created")
    assert created["unit_change"]["spec_id"] == new_spec
    assert created["unit_change"]["offer"]["start"] == CONSTANT_2023
    produced = [f for f in frames if f["event"] == "activity.step" and f.get("produced")]
    assert [f["step_id"] for f in produced] == ["u3"]
    # The redrawn card names the plan step the card it replaced came from.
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
    # The model reads the new card with no word of the swap.
    recalled = conversation.recall_part(part="canvas", component_id="cmp_01unit0002")
    assert "replaces" not in recalled

    # A state read gives the turn as its stream showed it: no reply, and the
    # change in words with no spec_id.
    shown = f"Change {TITLE} to constant 2023 US dollars."
    (closed,) = read.json()["closed_since"]
    assert (closed["user_message"], closed["reply"]) == (shown, "")
    assert read.json()["turn"]["user_message"] == shown
    # Its stored card names the card it replaced and carries the unit offer
    # its frame did, so a page that never got the frame draws the same card.
    (card,) = closed["cards"]
    assert (card["component_id"], card["replaces"]) == ("cmp_01unit0002", "cmp_01unit0001")
    assert card["unit_change"] == created["unit_change"]


@pytest.mark.parametrize(
    ("unread", "offered"), [(False, ["USD", "EUR"]), (True, ["USD"])], ids=["read", "unread"]
)
async def test_a_unit_change_reads_the_new_datasets_currencies_for_the_redrawn_card(
    pg_engine: AsyncEngine, unread: bool, offered: list[str]
) -> None:
    """The dataset route 5 stores for the new unit lists euros beside US dollars on route 7,
    which the conversation holds none of: the change reads them, and the redrawn card
    offers both. Where route 7 does not answer, the card is still redrawn, offering the
    units its own part lists."""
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
    """A card kept off the canvas (`auto_add` false) gets no `unit_change`:
    the route refuses a card that holds no block."""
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
    """A refused write of the redrawn card ends the turn on the documented
    lead, and the canvas keeps the card it showed."""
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
    """The redrawn card changes unit again from another instance, which holds
    none of the first instance's process state."""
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
    """dfo-apis' routes a change of a card's years reads the dataset's copy over them
    from (`WindowCopies`), the process's dfo-apis client for the test unless a test
    installs its own."""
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
    """A turn pauses on a unit question and resumes on its answer, or on a
    skip, which goes on in the unit the question started on. A unit the spec
    is not served in is re-read through Search, and the agent draws a card on
    the spec it is told to fetch. The card's `unit_change` names that spec and
    starts on that unit, and a unit change on it applies."""
    search = Search()

    def spec_id() -> str:
        """The spec the answer tells the agent to fetch: the re-read, if any."""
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
        # The answer's re-read and the later unit change both resolve a definition.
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
# The title the user gave the card through Edit Card: the platform's stored intent holds it.
_EDITED_TITLE = "What France gives Kenya, current US dollars"


def _two_cards_app(pg_engine: AsyncEngine) -> Any:
    """An app whose first turn draws two cards on one frame, the second a sibling."""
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
    """The executor of a unit change on card cmp_01unit0001, whose stored title
    is the user's edit, redrawn as cmp_01unit0002; `before_fetch` and
    `before_write` run first when the new unit is fetched and when the redraw
    is written. `calls` collects the tools called."""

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
    """Of two cards drawn by one answer, the one whose unit changes is
    replaced in its slot: `component.created` names the card it replaces, the
    new card keeps the old one's pin, note and the user's title, each in the
    new unit where it named the old, a row hint over both names the new card,
    a comparison hint, which aligns units, drops it and with it the hint, and
    the sibling stays as it was."""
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
    """The user removes the card while its new unit is read: the swap finds
    no slot under the canvas lock, so the turn ends on the stale refusal's
    sentence, and neither the redrawn card nor its digest entry appears."""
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
    """The user removes the card while its new unit is fetched: the change
    ends on the stale refusal's sentence and `write_component` is never
    called."""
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
# The frames a Studio turn pauses on: a plan card, a new version of one, and a question.
_PAUSING_FRAMES = {"PlanProposed", "PlanVersioned", "ElicitationRequest"}


def _replaces_set_in(tree: ast.Module) -> set[str]:
    """Each function of `tree` that sets a `replaces`: by a keyword, a dict
    key, a subscript store (`x["replaces"] = ...`) or an attribute store
    (`x.replaces = ...`)."""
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
    """`_replaces_set_in` finds a `replaces` set each way Python can set one,
    so the guard below cannot miss a new route setting it."""
    assert _replaces_set_in(ast.parse(source)) == {"f"}


def test_a_card_replaces_another_only_on_the_edit_routes_which_never_pause() -> None:
    """`component.created` names the card it `replaces`, whose slot the new
    card takes. Only two functions of `harness.studio.edit` set it: `swapped`,
    which builds the card swap of a unit change (`apply_unit`) and of an Edit
    Card rebuild, and `_swap_frames`, which writes that swap's frames. That
    module names no frame a turn pauses on. So no card the agent removed
    before a pause is replaced once the turn resumes, and the client holds
    no removal across a pause. `swapped` also stores the replaced id with
    the new card, and the state read's `harness.studio.routes.reads._stored_card` gives
    that stored id back, setting nothing new."""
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


# --- `apply_change`: a card's years and places, through the unit's own flow --


def test_a_converted_unit_never_reaches_a_change_edit_as_a_facet() -> None:
    """A converted unit's coordinate text is no graph node, so a change's fetch binds
    no unit facet to it. The decision or the series serves the unit."""
    facets = {"provenance": {"ref": "CRS"}, "unit": {"ref": "USD/constant/2024/donor"}}

    assert gate._decision_unit_facets({}, SPEC, None, facets) == {"provenance": {"ref": "CRS"}}


def _changes_app(pg_engine: AsyncEngine, **members: Any) -> Any:
    """A first turn drawing France's aid to Kenya, 2015 to 2023, its search answered
    by the `/v2` answer (`Answers`), which lists the units the part converts into."""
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
    """The card draws 2015 to 2023 of a spec Search serves from 1978 to 2024.
    A change of years fetches the spec over the new window, keeps the card's
    arguments, and redraws the card in its slot, retitled, with both offers."""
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
    """Every card title the repository's JSON fixtures hold: the title of each
    object drawn as a card (a card type, or a `frame_ref`), with the titles
    this module's own tests and the edit tests draw cards under."""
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
    """Over every recorded card title, a change to 2010 to 2024 ends the title
    on the new period, and the title names no other year."""
    retitled = changed_title(
        title, change_move(title, WindowChange(kind="window", start_year=2010, end_year=2024))
    )

    assert retitled.endswith(", 2010 to 2024")
    assert set(re.findall(r"(?<!\d)\d{4}(?!\d)", retitled)) == {"2010", "2024"}
    assert len(retitled) <= 120


@pytest.mark.parametrize("title", _RECORDED_TITLES)
def test_a_changed_cards_title_names_only_its_new_places(title: str) -> None:
    """Over every recorded card title, a change of Kenya to Uganda names
    Uganda and not Kenya, keeping the period the title ended on."""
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
    """Whether the card `created` announces offers the change `step`."""
    changes = created.get("card_changes") or {}
    return {
        "unit": "unit_change" in created,
        "years": "window" in changes,
        "places": any(p["role"] == "destination" for p in changes.get("places") or ()),
    }[step]


def _kept(fetched: Mapping[str, Any], step: str) -> bool:
    """Whether the retrieval `fetched` keeps what the change `step` set."""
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
    """Each change edits the dataset the card draws: years, places and unit
    each survive a change of another, and the card offers the second change
    after the first. The state read marks each change's turn with the card
    it named and what changed."""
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
    """Jev reads the question the user typed before three card changes, and none of
    the lines the changes wrote in the turns' records."""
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
    """France to Kenya binds one place in each of its roles, and Search is
    asked for none of them as it draws. A change of the recipient reads
    Search's places for that role once, resends the provider's place with it,
    and the title names the new recipient."""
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
    # A line chart draws at most `MAX_LINE_CHART_SERIES` series.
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
    # The change posts route 7's edit for Uganda, of the card's own dataset, and reads
    # the copy route 5 stores for it. Route 5 keeps the provider the base binds.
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
    # The card keeps its own spec's block and draws the copy, whose definition the
    # turn records.
    stored = conversation.components[created["component_id"]][card_unit.CARD_UNIT_KEY]
    assert stored["spec_id"] == SPEC
    assert stored["dataset_id"] == drawn_spec
    assert stored["places"] == {"destination": ["country/UGA"], "origin": ["country/FRA"]}
    assert drawn_spec in conversation.turns[-1]["identities"]


def _assert_names_served(
    conversation: Any, component_id: str, spec_id: str, places: set[str]
) -> dict[str, Any]:
    """The change turn's record line and card `component_id`'s
    `fetched_with` name `spec_id`, the spec the card's retrieval was served
    under, with the card's arguments, and the turn records its `/v2` definition,
    which names the recipients `places`. Neither names the spec the card was
    changed from. Returns the turn's record."""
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
    """`_assert_names_served`, and the turn's one reading is of the part
    Search answered for `spec_id`, naming the recipients `places`, with its
    block. It names the spec the card was changed from nowhere."""
    record = _assert_names_served(conversation, component_id, spec_id, places)
    assert [r["spec_id"] for r in record["readings"]] == [spec_id]
    assert spec_id in record["specs"]
    assert SPEC not in json.dumps(record["readings"])


async def test_a_unit_change_after_a_change_of_places_records_the_retrieval_it_drew(
    pg_engine: AsyncEngine,
) -> None:
    """After the card moves to Uganda, a unit change reads the card's spec in
    the new unit and fetches it over Uganda. The turn records the retrieval
    that fetch drew, Uganda in constant 2023 US dollars, and no reading of the
    spec in the new unit, which names Kenya."""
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
    """After the card moves to Uganda, a unit change to constant 2023 US
    dollars draws its retrieval over Uganda, which Search refuses to read
    again. The turn records no reading of it, and the next turn's ledger
    closes the prices of the card's spec, of the spec Search read in that
    unit and of the retrieval the card draws, so no fetch of one defaults
    them."""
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
    """The canvas write of a card a change of places redrew fails: no card is
    published, the turn ends once on the error a failed write ends any card
    change on, Search is not asked to read the retrieval again, and nothing
    else is logged as a fault."""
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


# A resubmit Search refuses, as data-mcp relays one (`basis_alignment.PART_IS_WHOLE`).
_NOT_RESOLVED: Mapping[str, Any] = {
    "code": "upstream_error",
    "retry_mode": "do_not_retry",
    "message": "The identity cannot be resolved: identity_not_resolvable.",
    "upstream_code": "identity_not_resolvable",
}


def _resubmit_app(
    pg_engine: AsyncEngine, answer: str, **kwargs: Any
) -> tuple[Any, Changer, _ResubmitSearch]:
    """A first turn drawing France's aid to Kenya, whose card a `_Changer`
    redraws and whose drawn retrieval Search answers as `answer` says."""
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
    """The owner's log lines for an ending frame it dropped as a second one."""
    return [r.getMessage() for r in caplog.records if "second ending frame" in r.getMessage()]


async def test_a_card_removed_while_a_change_of_places_redraws_it_is_not_read_again(
    pg_engine: AsyncEngine, caplog: pytest.LogCaptureFixture
) -> None:
    """The user removes the card while its change of places is written: the
    swap finds no slot, the turn ends once on the stale refusal's sentence,
    and Search is not asked to read the retrieval the card would have drawn."""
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
    """A resubmit of the retrieval a changed card drew that Search refuses,
    answers under another spec_id or not as `definite`, that times out, or
    that raises leaves the change made: the card is redrawn in its slot, one
    warning names the retrieval, and the turn's line, the card's
    `fetched_with` and its identities name the served spec, with no reading
    or block of it."""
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
    """The card's frames reach the client while Search has not answered the
    read of its retrieval. The client leaves then: the read is cancelled,
    and the turn, closed `abandoned` when the next one opens, keeps the
    change with the served spec's line and identity."""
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
    """A Stop while Search reads the retrieval a changed card drew cancels the
    read and ends the turn `cancelled`, and the turn keeps the change with
    the served spec's line and identity."""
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
    """Search holds the read of a changed card's retrieval past
    `DRAWN_READ_DEADLINE_S`: the read is cut off, and the change closes as
    done, naming the served spec with no reading of it."""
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
    """A unit change of a card with no scope reads its spec in the new unit,
    and keeps that block only for a redrawn card that can change
    (`CARD_UNIT_KEY`), so with none it keeps no block. The block of a
    retrieval a card change drew over a scope (`turn.identities`) is kept."""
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
    """Route 7's places, keeping the definition of the dataset each read asks for,
    as route 6 serves it, and the visitor each read serves."""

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
    """After a change of years, route 7 is read for the card as it stands, by the
    picker and by a change of places alike: the dataset route 5 stores for the card's
    dataset with the years its scope names and the places on each role, so route 7
    lists one role's places with data beside the other's and over those years. The
    picker's calls name the visitor its request names."""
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
    """Kenya's data runs from 1978, Uganda's from 1999 to 2020. After the card
    moves to Uganda, the card offers Uganda's years, widened to the years it draws.
    Where Search states none, it offers no years. The copy route 5 stores for the
    pick is the card's spec over Uganda, so route 4's describe of it states those
    years and the pick posts one edit, the one route 7 wrote."""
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
    # One route 5 edit, the pick's, whose copy route 4 describes for its years and
    # again as the retrieval the card drew.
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
    """The first turn's search named Kenya and France. Search answers the
    retrieval a changed card drew for its dataset with no words, and the block
    the turn records holds the rows that still name its places: both after a
    change of years, France's alone after the card moves to Uganda."""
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
    """The copy route 5 stores for a pick is the card's spec over the new places, so
    the years offered after the change are the ones route 4 states for that copy, and
    the change posts no other edit. A fetch that comes back empty ends the change, and
    the card keeps its offer."""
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
    """A copy whose definition differs from the card's spec by more than the places
    the card shows is another dataset, so its years are not the card's."""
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


# The facets the data API elected for France's aid to Kenya, as the drawn
# series' coordinates name them.
_ELECTED = {
    "provenance": "provenance/OECDDAC2A",
    "measurementMethod": "GrantEquivalent",
    "unit": "CurrencyUSD",
}
# `_ELECTED` as a route 5 edit binds them, under the contract's facet keys, as the read
# of the copy under that edit states them (`as_asked`).
_ELECTED_BOUND = {
    "provenance": {"ref": "provenance/OECDDAC2A"},
    "measurement_method": {"ref": "GrantEquivalent"},
    "unit": {"ref": "CurrencyUSD"},
}


def _faceted(outcome: dict[str, Any], facets: Mapping[str, str]) -> dict[str, Any]:
    """`outcome`, a `write_component` outcome, its series counted under `facets`."""
    for series in outcome["component"]["fact_summary"]["series"]:
        series["coordinates"] = {"destination": "country/KEN", **facets}
    return outcome


class _FacetedChanger(Changer):
    """A `_Changer` whose redrawn cards count their series under `facets`."""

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
    """The fetch binds the source, method and unit the card was drawn with, so
    the data API elects none again. A redraw counting another one is refused,
    and the card stays."""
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
    """Search reads the card's spec in the new unit with its source and
    method bound, and the unit left to the request."""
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
    # The card states nothing its dataset leaves unstated, so route 7 lists the places
    # of the card's own dataset.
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
    """The list of a card's places, and a change to one, are refused for good with the
    engine's reason. Another refusal's detail, which can name an id, is not shown."""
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
    """An apis that mounts no `/v2` datasets routes: route 7 answers
    `route_group_absent`."""

    async def read_place_options(self, **_: Any) -> Any:
        raise LiveApisError(status=404, code=ROUTE_GROUP_ABSENT, retryable=False)


async def test_an_apis_serving_no_options_door_stops_the_cards_offering_places(
    pg_engine: AsyncEngine,
) -> None:
    """A change of places meets `route_group_absent` and answers `capability_unavailable`,
    as the places read does after it, and the card offers its years and no
    places."""
    app = _changes_app(pg_engine)
    app.state.studio.place_options = ApisPlaceOptions(
        base_url="http://apis.test",
        client=_NoDoorApis(),  # ty: ignore[invalid-argument-type] -- the one read the reader makes
    )
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        # The change meets the 404 first, then the places read finds the
        # offers stopped.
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
    """The places a change names are checked against Search's list before
    the stream. A door that cannot be read refuses the change, to retry, and
    one that refuses the card's places refuses it for good."""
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
    """With the places door off by the deployment's setting, a card offers no
    places, and a change of places answers as the picker does, 503
    `capability_unavailable`, with the conversation and its card as they were."""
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
    """A place Search does not list is refused once its list is read; the
    places the card shows, and more than its chart draws, before any read.
    The conversation and its card stay as they were."""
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
    """A retrieval that holds no rows for the new years or places is refused.
    No card is written, and the card on the canvas keeps its offers. Search
    lists a place it cannot count coverage for, so a listed place can come
    back empty."""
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
    """The model's subtitle and description, written about the old years or
    places, are dropped, and an axis label is kept only when it names no year
    and no place the card showed, so the chart shows what it derives from its
    data there. A `comparison` hint, which aligns its members' units, keeps a
    card whose unit did not change. The state read's card states the new
    card's facts."""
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
    """A first turn drawing France's aid to Kenya in `year` alone as a `type_` card, its
    search answered with `part`, by default as `_changes_app` answers it."""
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
    """A card drawing 2023 alone offers its years with `start_year` equal to
    `end_year`, and a change to 2020 alone fetches that one year as a range.
    A card asked for its latest year drops that window from its intent, so
    the redrawn card shows 2020 and not the latest year again."""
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
    """A line chart of a dataset read over 2023 alone offers every year its series hold,
    and a change to 2015 to 2022 fetches that range and draws a line over it, in the current
    dollars the card showed. Constant prices are one unit change away, which keeps the span."""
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
    """A key number for 2023 moved to Uganda fetches Uganda at 2023 alone, so
    the value drawn is the year its title keeps, whatever Uganda's latest
    year is. The picker and the change read the places door over 2023 alone
    too. Where Uganda holds no figures for 2023, the change ends as a
    retrieval with no figures, and the card keeps its slot and offers."""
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
    """A key number shows one value: its years change one at a time, and each
    role takes one place."""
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
    """Whether a role takes several places is the chart's, fixed when it is
    drawn. A chart of one recipient cut to another keeps `multiple`, and a
    change adding a place back is drawn, its `select` naming every place."""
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
    """After a change of places, the turn's record and the card's digest
    entry name the `get_data` arguments that draw the card: the spec its
    retrieval was served under, which binds the new places, with the card's
    arguments. The canvas the model recalls names the card's old spec
    nowhere."""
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
    """An Edit Card model that rewrites the card as a table."""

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
    """A card changed to Uganda and then rebuilt through Edit Card reads what
    the changed card read: its scope, Uganda's label and its encoding."""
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
    """An Edit Card model that narrows the card's recipients to Uganda, in
    place."""

    async def __call__(self, **_: Any) -> dict[str, Any]:
        select = {"stat_var": "dcid:Aid", "financingRecipient": ["country/UGA"]}
        return {"text": "Uganda alone.", "patch": {"select": select}, "recreate": None}


async def test_an_edit_card_revise_offers_the_places_the_revised_card_draws(
    pg_engine: AsyncEngine,
) -> None:
    """A card on Kenya and Uganda narrowed to Uganda through Edit Card, in
    place. Its stored offers follow the revised card: the recipient shows
    Uganda alone, so a change back to Kenya and Uganda is applied, and a
    change to Uganda alone is refused as the card already showing it."""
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
    """A bar chart of one series draws its periods, and a second place would
    turn it into one bar per place at one period. It offers one place per
    role, and a change adding a place is refused."""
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


# A retrieval scoped to Togo. The model named the places as spoken under their own role
# names. The fetch read route 5's copy of the dataset with Togo's ref on the recipient
# role and the facets `facets` binds where given (`WindowCopies`), and the card draws
# that copy's frame.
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
    """The card draws the copy its fetch read, and reads the places the copy's own
    block states under that block's roles: its places read posts a role the block binds,
    and a change of the other role fetches it again by Togo's ref."""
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
    """A card fetched under a facet draws the copy whose definition binds it, and offers
    that copy's changes though its series name no facet. A change of places edits the
    copy, so the dataset it reads binds the same source."""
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
    """On a card served in constant 2023 US dollars, the year in the unit's
    words is no period. A change of years keeps them in the title, and keeps
    an axis label that names only the unit."""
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
    """However many places a change names, the title lists whole labels as far
    as they fit, closes on "and N others", and ends on the whole period."""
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
    """An Edit Card model that retitles the card, in place."""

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
    """Its members are the largest at one period, so another year or other
    places would draw them under a ranking they do not hold. It offers
    neither, a change of either is refused as one it does not offer, and the
    stored card keeps the mark and its record of the cut, whether or not its unit can change, through
    an Edit Card retitle in place and a rebuild in its slot. A card stored
    before encodings were kept holds no mark (`UnitCard.roles` `None`, `cut`
    false), so whether it was cut cannot be read: it offers no years or
    places through either edit, and keeps its unit offer."""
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
    """A conversation holding card `cmp_1` on `_REF`, of a spec that converts
    into no other unit and states no years it holds, with the card it wrote:
    the card offers only its places. Its entry keeps its `UnitCard`."""
    block = copy.deepcopy(spec_block())
    for key in ("price_bases", "unit_conversion", "years_with_data", "download", "coverage"):
        block["resolved"].pop(key, None)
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
    """A title edit while Search's places door cools down serves no places,
    and the entry keeps the card, so the picker returns, with what earlier
    changes set, once the door opens again."""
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
    """A card stored with no chart encoding (`UnitCard.roles`), as cards
    written for a unit change alone were, offers no years or places, since
    a change of either cannot be checked against what it draws, and keeps
    its unit offer."""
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
    """A card drawn on a copy whose part names no recipient, over a retrieval that
    named no label for Togo, offers no change of Togo's role, and a title built after a
    change of its other role names no ref and leaves the places out."""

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
    """Once a places read learnt apis serves no door, a change of places
    answers what the places read does, before reading the card's offer."""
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
    """Leave `part`, a copy's, no change but one of its places: it converts into no other
    unit, and its coverage states no years."""
    part["alternatives"] = [one for one in part["alternatives"] if one["active"]]
    del part["coverage"]["from"], part["coverage"]["to"]


async def _stop_offers(app: Any) -> list[float]:
    """Stop `app`'s places offers, as a read meeting an apis with no options
    door does, and return the clock that resumes them."""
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
    """The `card_changes` of the one card the turn after `since` closed on."""
    state = await client.get(
        "/api/studio/state", params={"conversation_id": CONVERSATION, "since": since}, headers=AUTH
    )
    (card,) = state.json()["closed_since"][0]["cards"]
    return card["card_changes"]


async def test_a_card_drawn_while_the_offers_are_stopped_offers_places_once_they_resume(
    pg_engine: AsyncEngine,
) -> None:
    """A card whose one possible change is of its places, drawn while a
    places read has stopped the offers, offers none then and its places once
    the offers resume. What it can offer is stored from the card alone."""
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
    """The same holds for a card Edit Card rebuilds in place of one."""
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
    """The subject stays whole and the title opens on it, and the flow falls
    back to a count of its places."""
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
    """Narrowed to 2018 to 2020 on an answer that states no years with data,
    the card still offers 1978 to 2024, and a change back to them is drawn."""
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


# --- a card on a sum of its one retrieval ------------------------------------

_SUM_OPS = {"spec_id": "ops_" + "c" * 32, "content_version": "ocv_" + "3" * 32}
_SUM_PARAMETERS = {"aggregation": "sum", "group_by": ["time_period", "financingRecipient"]}
# The pair the store holds the first retrieval under, minted with extra
# columns, beside the pair the data API serves it under (`_REF`).
_STORED = {"spec_id": SPEC, "content_version": "cv_" + "8" * 32}
# The pair the analysis runner records the retrieval it summed under, which
# is neither of the other two.
_RUNNER = {"spec_id": SPEC, "content_version": "cv_" + "7" * 32}


def _sum_recipe(
    stored: Mapping[str, str],
    served: Mapping[str, str],
    parameters: Mapping[str, Any] = _SUM_PARAMETERS,
) -> dict[str, Any]:
    """The recipe dfo-apis' runner stores for the sum by year and recipient
    of the retrieval the store holds as `stored` and the data API serves as
    `served`, each node naming its frame (`common.apis.recipe`)."""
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
    """`written`, whose one retrieval the store holds as `_STORED`."""
    lineage = written[CARD_LINEAGE_KEY]
    (member,) = lineage.lineage
    stored = ProvenanceInput(_STORED["spec_id"], _STORED["content_version"], member.manifest)
    written[CARD_LINEAGE_KEY] = replace(lineage, lineage=(stored,))
    return written


def _on_sum(written: dict[str, Any], ops: Mapping[str, str]) -> dict[str, Any]:
    """`written`, a card on its retrieval's frame, drawn on the sum `ops` of it."""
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
        # The family ref each sum's series carry, by the sum's spec_id: the
        # `dcid:<spec_id>` apis writes on a summed retrieval's series, for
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
    """`_Changer` for a card on a sum: each retrieval is kept in `provenance`
    as the executor keeps one, stored under a pair of its own beside the one
    it is served under, as a frame minted with extra columns is, and only a
    served pair can be described. Each redraw is on the sum the write names."""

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
                # A sum's series carry the family ref of the spec its retrieval is served under.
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
    """The first turn draws France's aid to Kenya on the sum by year and
    recipient of its retrieval, called with `parameters`, whose recipe the
    runner serves; with `year`, as a key number drawing that year."""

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
    # The runner the server builds holds the executor's provenance store.
    app.state.studio.provenance = provenance
    return app, provenance


@pytest.mark.parametrize("change", [YEARS, UGANDA], ids=["years", "places"])
async def test_a_card_on_a_sum_changes_by_summing_its_new_retrieval_as_recorded(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any]
) -> None:
    """The card draws the sum by year and recipient of its one retrieval. It
    offers years and places, and no unit. A change fetches the retrieval over
    the new scope, sums it with the parameters the recipe recorded, writes
    the sum's lineage from the new retrieval, and redraws the card on the sum
    in its slot, offering its changes again."""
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
    """`_SummedChanger` over a key number on the sum, drawn at 2022 and stored with a
    change from 2021."""

    async def __call__(self, *, tool: str, args: dict[str, Any], **kw: Any) -> dict[str, Any]:
        answer = await super().__call__(tool=tool, args=args, **kw)
        if tool == "describe_component":
            answer["component_body"]["stored_intent"] = {**_HEADLINE, "frame_ref": dict(_SUM_OPS)}
            answer["resolved_payload"] = {"component": {"type": "stat_card", "period": "2022"}}
        return answer


async def test_a_headline_on_a_sum_moved_fetches_the_year_it_draws_alone(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A key number on a sum compares 2021 with 2022. The members a sum adds up can
    differ from year to year, so its change of places fetches 2022 alone and does not
    compare two totals of unlike members."""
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
    """A sum refused over the new data ends the change on the retrieval's
    step: nothing is written, and the card keeps its slot and offers."""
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
# A title in the unit Search recorded for UK ODA (`prices_decision_uk_oda.json`:
# "constant 2024 US dollars"), whose base year falls after the years it holds.
_CONSTANT_TITLE = "ODA from the United Kingdom in constant 2024 US dollars, 2010 to 2020"


def _in_constant_2024_dollars_through_2020(move: ChangeMove) -> ChangeMove:
    """`move` on a spec served in constant 2024 US dollars, holding data up to
    2020, so its unit's base year lies outside the years it offers."""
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
    """A sum's title that counts no members keeps its subject and its measure
    as a plain card's does, with the new period after a change of years and
    the new place where the title named the old one. The input is the
    recorded sum of health aid to Kenya, changed to 2012 to 2018, then to
    2014 to 2020, then to Uganda."""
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
    """A sum's title may count the members it adds up, which a change can
    alter. Such a title is built from the measure the card's Search block
    heads its sentence with (here the recorded sum of health aid to Kenya's
    "Gross ODA disbursements"), places and period, and an axis label stating
    a count is dropped, so neither states a count the new sum may not have,
    and the measure is the block's whole heading."""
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
    """A frame view's dimension of facet `axis`, holding `values`."""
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
    """The card sums series that share one source, method and unit, which
    its retrieval holds alone. A new retrieval holding two units or methods,
    or one other than the card's, would sum unlike figures or relabel them,
    so the change is refused once the new retrieval is read, before
    `aggregate` is called, and nothing is written."""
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
    """Every series under the sum shares one source, method and unit, which
    the sum's own series name. The refetch binds all three, a new retrieval
    holding them alone is summed, and the redrawn sum is checked for them."""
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
    """`_SummedChanger` over a retrieval holding `units`, of which a new
    retrieval holds only the one its fetch binds, else all of them."""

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
    """A retrieval holding two units is summed in the one the recipe pins,
    since `aggregate` sums the pinned unit's rows alone. A change binds the
    pinned unit on the refetch, so the new retrieval holds it alone and is
    summed with the pin, as recorded."""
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
    """`_SummedChanger` whose platform stores and binds a sum's select as the
    data API does: the card's stored intent selects the family ref its sum's
    series carry (`dcid:<spec_id>` of the spec its retrieval is served
    under), and a write selecting a `stat_var` the drawn frame does not hold
    is refused `binding_invalid`."""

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
    """A sum's series carry its family ref, `dcid:` and the spec its
    retrieval is served under, and the card's select names it. A change
    fetches a retrieval served under another spec, so the redraw selects
    that spec's ref, and the platform binds it. The redrawn card offers its
    changes again, keeps the `aggregate` step on its canvas entry, and a
    second change on it sums and redraws as the first did."""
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
    """The recorded sum of health aid to Kenya, changed to 2012 to 2018 and to
    Uganda. Its stored select names the family ref of the spec its retrieval
    was served under, which each new sum frame lacks, and the platform
    refuses a select naming a value its frame lacks. Redrawn with the new
    retrieval's spec, every value the select names is one the new frame's
    view holds."""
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
    """A `RowReader` whose rows and kinds go unread."""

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
    """The recorded sum of health aid to Kenya, changed to 2012 to 2018 and to
    Uganda, decided over each new sum frame's recorded view as the change decides
    it: the card selects the family ref of the spec its new retrieval is served
    under, the one value of `stat_var` that view holds."""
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
    """A key number selecting every series needs its frame's rows to find the select
    that covers them. Changed to 2020 with its rows unread, it is written as drafted,
    with no window, and without the stored change, whose basis compares years of the
    old frame; the reply says why."""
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
    """What the page reads off a change's stream: each frame's event, with a
    step's id and status."""
    return [
        (f["event"], f["step_id"], f["status"]) if f["event"] == "activity.step" else (f["event"],)
        for f in frames
    ]


async def test_a_refused_sum_ends_as_a_plain_cards_refused_change(
    pg_engine: AsyncEngine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The site gives a change's prompt back on what the harness answers: a
    refusal before the stream, or a stream ending with no card. A sum refused
    in the stream ends on the frames a plain card's empty retrieval ends on,
    and a change refused before the stream answers the plain card's 422, so
    the reader's allowance is given back alike."""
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


# --- recorded cards: a change of places rewrites the role's own column -------

_RECORDED_CARDS = json.loads(
    (Path(__file__).parents[2] / "fixtures" / "cards" / "recorded_card_selects.json").read_text()
)


def _recorded_move(name: str, role: str, chosen: list[str], entities: list[str]) -> Any:
    """A change of the places `role` shows on the recorded card `name`, from
    `chosen` to `entities`, with the card's recorded type, title and select
    as its stored intent."""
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
    """The recorded debt card for Kenya writes no recipient in its select,
    its places being the retrieval's. Changed to Uganda, it writes the select
    the recorded redraw for Uganda wrote."""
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
    """Health aid to Kenya by provider, recorded, writes eight providers as a
    list beside its one recipient as one value. A change of either role
    rewrites that role's column in its own form, and the other entry stays
    as recorded."""
    recorded = _RECORDED_CARDS["health_aid_kenya_by_provider"]["written_select"]
    shown = chosen if chosen is not None else recorded["financingProvider"]
    stored, move = _recorded_move("health_aid_kenya_by_provider", role, shown, entities)

    intent, _ = redrawn_intent(stored, dict(REF), move)

    assert intent["select"][column] == written
    assert {k: v for k, v in intent["select"].items() if k != column} == {
        k: v for k, v in recorded.items() if k != column
    }


def test_a_change_of_places_leaves_another_role_naming_the_same_place() -> None:
    """Health aid to Kenya by provider, recorded, with Kenya also named as its
    provider: a change of the recipient rewrites `financingRecipient` and
    leaves `financingProvider` naming Kenya."""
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
    """The sum's own series name no source, as a sum whose frame carries no
    facet column draws them. The source is read from the retrieval's frame
    (the recorded CRS source of the live sum of health aid to Kenya), bound
    on the refetch, and a new retrieval counted from another source is
    refused before it is summed. A changed sum's canvas entry names the
    `aggregate` step beside the `get_data` arguments."""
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
    """A card change marks its turn. A release that does not know the mark
    then runs an ordinary turn. It merges only the keys it knows into the
    stored state, so the turn index moves on and the mark stays as written.
    The state read reports no card change on that later turn, and the
    change's own turn keeps it."""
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


# The years a trend fetch of France's aid to Kenya reads, over which a fetch
# serves its money in constant prices by default.
_TREND = {"window": {"kind": "range", "start_year": 2010, "end_year": 2022}}


@pytest.mark.parametrize(
    ("drawn", "kept"),
    [("CurrencyUSD", False), ("ConstantUSD_2023", True)],
    ids=["served-in-another-unit", "served-in-the-drawn-unit"],
)
def test_a_gated_change_redraws_the_card_without_a_unit_it_no_longer_serves(
    drawn: str, kept: bool
) -> None:
    """A card on France's aid to Kenya, drawn in `drawn` with a provenance
    facet, is read through the series that serves the part in constant
    2023 US dollars. The card redrawn draws that series, and drops
    its unit facet when the card was drawn in another unit."""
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
    """A card drawn on France's aid to Kenya binds the current US dollars it
    was drawn in, and the user since picked constant 2023 US dollars for the
    part. A change of its years drops that unit from the part's facets, so
    the decision picks the unit: the part is read through its series in
    constant 2023 US dollars, never refused for naming another unit."""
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


# A provenance facet a trend fetch of France's aid to Kenya binds.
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
    """An app whose first turn fetches France's aid to Kenya over 2010 to 2022,
    and `facets` when given, Search answering its `/v2` part (`answer`), and draws a
    card on `series`, by default the series a default serves it through. Returns the
    app, its Search, the series and the card's frame."""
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
    """`_defaulted_app`'s card, with Search then resolving, or when `refuses`
    refusing, every resolve, changes its recipient to Uganda, data-mcp
    holding the card's series no longer when `stale`. Returns the app, the
    change's frames, the changer, the search and the series."""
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
    """`_defaulted_app`'s card, its fetch over `facets` when given, changed
    to Uganda and then rebuilt as a table through Edit Card. The change's
    record line and the rebuilt card's `fetched_with` name the part its
    series stood for, over the card's places and the facets the series was
    resolved with, and the unit served, never the series."""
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
    """A card drawn on the series a fetch served France's aid to Kenya through
    in constant prices changes its recipient to Uganda. The record line, the
    card's `fetched_with`, the turn's identities and readings, the digest and
    the next turn's ledger name the part, never the series, and its
    `fetched_with` the unit served."""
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
        # The ledger's `unit_defaults` links each series to its part for
        # closing prices; the model reads its readings.
        "ledger": (conversation.prior_ledger_state() or {}).get("readings"),
    }

    assert {name: series in json.dumps(shown) for name, shown in surfaces.items()} == dict.fromkeys(
        surfaces, False
    )
    # The turn holds no identity or reading of the retrieval the card drew.
    drawn = changer.redrawn[-1]
    assert drawn not in json.dumps([surfaces["readings"], record.get("identities") or {}])


def _resolves(search: Search) -> list[dict[str, Any]]:
    """The route 5 edits `search` was posted to read a series of the France to Kenya
    part, which leave its places alone, apart from the reads of the retrievals a
    change drew over other places (`harness.studio.edit.reads.drawn_readings`)."""
    return [posted for posted in search.posted if "roles" not in posted.get("set", {})]


async def test_a_place_change_keeps_a_defaulted_cards_constant_unit(
    pg_engine: AsyncEngine,
) -> None:
    """A place change of a card drawn on a default's series fetches that
    series over the new places with no resolve: its identity binds the unit
    and facets, and leaves the places to the scope."""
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
    """data-mcp holds a defaulted card's series no longer, so `get_data`
    refuses it: the change resolves the part again in the card's constant
    2023 US dollars, once, and fetches the series it answers."""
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
    """The card draws 2023 in current prices, the default for one year, and the next turn
    reads its data over `since`, in constant prices unless it names current ones. The change
    keeps the card's prices, and the money it shows stays a default unless current prices
    were asked since."""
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
    """The user changes the unit of a card drawn on the series a fetch served
    France's aid to Kenya through by default. The change reads the spec
    Search answered in the unit picked through the price gate, which holds
    the user's decision in that unit when it reads, and the next turn's
    ledger holds that decision on the card's series and on the part the
    series stood for."""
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
    """data-mcp holds a defaulted card's series no longer, and Search refuses
    the part in the card's constant 2023 US dollars over Uganda: the change
    is refused after the one refused fetch and no card is drawn, since the
    part is served in that unit or not at all. The user reads the sentence
    for a unit refusal, never the refusal written for the model."""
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
    """A card drawn on the series serving France's aid to Kenya in constant 2023 US dollars
    widens to 2010 to 2022, and the conversation holds the part `default` in current
    prices: the change reads the card's series and names the part, served by default."""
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
    """A trend fetch over a provenance facet served France's aid to Kenya in
    constant prices, and the card drawn on that series changes to Uganda,
    then its years. Each change fetches the series the fetch resolved, whose
    identity binds the facet, with no resolve, and names the part, never the
    series."""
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


# A key number for 2022 of France's aid to Kenya, stored as `decide` stores a headline
# with a change: the change's basis, and the window over it.
_HEADLINE = {
    "type": "stat_card",
    "title": "Aid to Kenya, 2022",
    "select": {"stat_var": "dcid:Aid", "financingRecipient": "country/KEN"},
    "window": {"start": "2021", "end": "2022"},
    "change": {"derivation": "difference", "basis": ["2021", "2022"]},
    "frame_ref": REF,
}


def _fetched_view(recipients: list[str], start: int, end: int) -> dict[str, Any]:
    """The view of a France to `recipients` frame a change fetched over `start` to
    `end`: its coverage of those years, and the recipients' dimension declared with
    their kind."""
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
    """The rows of that frame, each recipient's positive aid at each year."""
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
    """Answer the row reads of `make_charts` and of an edit from `held`, or leave them
    unread when it is None; the pairs read, in order."""
    read: list[dict[str, Any]] = []

    async def rows(ref: Any, query: Any) -> Any:
        read.append(dict(ref))
        if held is None:
            return frame_rows.FrameUnread(reason="failed")
        return frame_rows._placement(held, query=query)

    monkeypatch.setattr(decide, "placement_facts", rows)
    monkeypatch.setattr(charts, "placement_facts", rows)
    return read


# The pair the store holds each retrieval a `_DecidedChanger` serves under.
_STORE_CV = "cv_" + "8" * 32


class _DecidedChanger(Changer):
    """`_Changer` over a card stored as `stored`, each new frame described by
    `described` (a view, a whole reply, or an exception to raise) and stored under a
    pair of its own, as a frame minted with extra columns is. A stored stat card's
    resolved revision draws `period`."""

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
    """A key number compares 2021 with 2022. A change of its places fetches from 2021
    to the year it draws, and a change of its years to 2020 fetches 2019 to 2020, so
    the frame can hold the periods its change compares. The new series starts at the
    year drawn, so the frame covers that year alone, and the card lands with its value
    alone and says why, as a create on that frame would. A change of places keeps the
    window and names the new place; a change of years clears the window."""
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
    """A `_DecidedChanger` over `stored` whose new frame covers `years` of the place the
    change shows, and those places."""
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
    """A key number shows one year. A change of its places fetches from the first
    period its change compares to the year it draws, and keeps the change as stored, or
    drops it and says why when the new place's data (`covered`, where it differs from
    the years fetched) lacks one of the periods it compares. A
    change of its years fetches from the year before the one asked, and compares the
    two as a new key number does, unless its change compares from a start before that
    year ("since 2015"), which it keeps, or counts from the latest, which it keeps
    whole."""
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
    """A key number moved over a frame, its rows unread. A change of places draws the
    year it drew again, so it keeps the stored change, which was checked when it was
    written, where the new place's data (`covered`, where it differs from the years
    fetched) holds each period its basis names, and drops it and says why where it
    lacks one. A change of years works the change out again and cannot check it, so
    the card lands with its value alone and says why."""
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
    """The rows of a France to each recipient frame, each holding positive aid over the
    years given for it."""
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
    """`_DecidedChanger` whose written card draws the period the platform draws a stat
    card at: `latest`, the latest year the series it selects holds, inside its intent's
    window when it names one. With `latest` `None` the written card states no period."""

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
    """A key number's move fetches from the year before the one it draws, so the frame
    can hold that earlier year and not the year drawn. A frame covering no later year
    ends the change before any write. A frame whose other series holds the year drawn,
    while the series the card selects does not, draws the year before under a title
    naming the year asked, so the change ends after the redraw, and the card keeps its
    slot, as it does when the redrawn card states no year at all. Either way the reply
    says the data holds no figures for that choice."""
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
    """A key number moved to 2020 stores the scope its fetch widened to, 2019 to 2020.
    The picker still lists places over 2020 alone, the year the card draws, and a
    change of places then fetches from 2019, the first period its change compares."""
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
    """`_move` of a key number drawn at 2022."""
    move = change_move("Aid to Kenya, 2022", change)
    return replace(move, card=replace(move.card, single=True, drawn_year=2022))


@pytest.mark.parametrize(
    ("drawn", "start"), [(None, 2020), ("2022", 2019)], ids=["one-year", "widened"]
)
async def test_a_widened_fetch_of_a_part_refused_a_default_asks_the_same_unit(
    drawn: str | None, start: int
) -> None:
    """A part whose prices an earlier turn decided `default_refused` is read as asked.
    A key number's fetch widened to the year before the one it draws asks the same
    spec, with the same facets and arguments, as the one-year fetch: only the window
    moves, so no unit is chosen over the wider years."""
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
    """A key number drawn at 2022 moved to 2020 fetches from the first period its
    change compares, no earlier than the first year its data holds (1978). One drawn
    at a month, or whose drawn period went unread, one on a sum, and one on a series
    served by default whose link binds fewer facets than the card was drawn with
    fetch 2020 alone."""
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
    """A unit change fetches the key number's spec in the new unit over the years it
    had, so its change compares periods the new frame holds. The values that check its
    basis are read where the store holds the retrieval, and the change is written as
    stored with no sentence. Rows that went unread keep the change too, with a
    WARNING, since the change was checked when it was written."""
    app = _one_year_app(pg_engine, 2022)
    changer = _DecidedChanger(_HEADLINE, _fetched_view(["country/KEN"], 2015, 2022))
    pairs = _rows_at(monkeypatch, _held_rows(["country/KEN"], 2015, 2022) if read else None)
    async with app_client(app) as client:
        first = await stream_frames(
            client, "/api/studio/turn", studio_turn_body("France's aid to Kenya")
        )
        created = frame_of(first, "component.created")
        app.state.studio.recorder._executor = changer
        # The first turn's key number read its own rows for its change; only the edit's count.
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


# A bar of France's aid to Kenya and Uganda in 2022, ranked at 2022 as `decide` ranks
# one at a period.
_LISTED_BAR = {
    "type": "bar_chart",
    "title": "Aid to Kenya and Uganda, 2022",
    "select": {"stat_var": "dcid:Aid", "financingRecipient": ["country/KEN", "country/UGA"]},
    "window": {"start": "2022", "end": "2022"},
    "order": {"by": "value", "direction": "descending", "period": "2022"},
    "frame_ref": REF,
}


def _listed_bar_app(pg_engine: AsyncEngine) -> Any:
    """A first turn drawing `_LISTED_BAR`: a bar of two recipients at 2022."""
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
    """A bar of two recipients ranked at 2022. A change of places names other
    members, so it orders as an Edit Card naming them does: largest first, at the
    platform's own period, an ascending bar included, and keeps its window. A change
    of years draws one year, with no window, in the bar's own direction, at the
    platform's own period."""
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
    """A change decides what the card draws from its new frame's view. A frame whose
    description is refused, fails in transport or comes back empty ends the change at
    the redraw, logged with the card, and nothing is written."""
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
    """A line chart ordered by label names an order `decide` cannot state. Its change
    of years writes the order as stored, less a period the new frame does not cover,
    or one ranked under a stored window the change replaces."""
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
    """`_SummedChanger` over a trend on the sum that selects every series, each sum's
    view covering 2010 to 2024."""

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
    """A trend on a sum that selects every series needs its new frame's rows to find
    the select that covers them. Changed to 2010 to 2024, those rows are read at the
    pair `aggregate` answered, the sum's own, and never at its retrieval's. A card on a
    sum offers no unit, and a single card's years or places draw one period, which
    reads no rows, so this is the change that reads a sum's rows."""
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
    """A key number compares 2021 with 2022. A change of places fetches a frame
    covering 2022 to 2023, whose coverage shows 2021 absent, so with the rows unread
    the card is written without its change, and the reply says the data holds no
    value at one of the periods it compares."""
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
    """A card is redrawn as a create of its stored chart, which names its type. A
    stored chart naming none ends the change at the card's read, with nothing fetched
    or written."""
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
    """A card changed to 2010 to 2024 that `decide` refuses reads the sentence a
    change of years can act on. A trend selecting every series over a frame that lists
    only some of its values has no select covering them (`no_covering_select`): Edit
    Card asks for places or measures to be named there, which a change of years cannot
    do, and pressing the control again is refused the same way, so the reply reads the
    code's cause with no advice to ask again. A table of Kenya's aid holds 15 rows,
    past a cap of 10 (`over_limit` at the table's rows), and Edit Card's sentence asks
    for a shorter period, which the years control sets."""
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
    """The executor's answers to a fetch of frame `ref` and a card drawn on it."""
    return [
        {"outcome": "ok", "frame_refs": [dict(ref)], "summary": "fetched"},
        VIEW,
        written_component(component_id, ref, "Aid"),
    ]


def _chart_on(ref: Mapping[str, str]) -> Any:
    """The agent's `make_charts` call drawing one card on frame `ref`."""
    return make_charts_call(chart(frame_id_for(dict(ref)), type_=TYPE, title="Aid"))


async def _count_chip(pg_engine: AsyncEngine) -> tuple[list[dict[str, Any]], str]:
    """A France to Kenya answer whose count chip switches it to net
    disbursements; the frames of the chip's turn and the net spec_id."""
    net_ref = {"spec_id": FRANCE_KENYA_NET, "content_version": "cv_" + "5" * 32}
    # dfo-apis holds the net count, listing its units on route 4.
    search = Search()
    search.search.hold(
        StubDataset(
            part=search.part_for({}, FRANCE_KENYA_NET),
            definition=identity_v2.made(),
        )
    )
    # The gross count's part offers the net count as another measure.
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
    # The chip's fetch describes the net count on route 4 through the process's
    # dfo-apis client (`harness.plan.search.dataset_edit.described_count`).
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
    """A US health aid to Africa answer whose sector chip resubmits it with
    CRS 120 and 130; the frames of the chip's turn and the switched spec_id."""
    scope = _hashed_scope()
    pin = scope["compiled"]["spec_id"]
    switched_id, _ = _switched_answer(scope)
    first_ref = {"spec_id": pin, "content_version": "cv_" + "6" * 32}
    switched_ref = {"spec_id": switched_id, "content_version": "cv_" + "7" * 32}
    # dfo-apis holds the dataset route 5 stores for the sector switch, listing its units.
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
    """A turn opening on France's aid to Kenya, brought from Search; its
    frames and the seed's spec_id."""
    block = spec_block()
    # dfo-apis holds France's aid to Kenya, listing its units on route 4.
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
    """A dataset the `seed` node stores, a chip's switched reading or a seed
    brought from Search, which Search converts into US dollars: the card the
    agent draws on its frame offers its units, starting on current US
    dollars, as a card on a dataset the agent searched does."""
    frames, spec_id = await opening(pg_engine)

    created = frame_of(frames, "component.created")
    assert created["provenance"]["inputs"][0]["spec_id"] == spec_id
    assert created["unit_change"]["spec_id"] == spec_id
    assert created["unit_change"]["offer"]["start"] == _CURRENT


# A recorded route 4 answer (`answer-definite-fetch`): one definite CRS part.
_V2_DRAWN_PART: dict[str, Any] = json.loads(
    (
        Path(__file__).parents[2]
        / "fixtures"
        / "answers_v2"
        / "answer-definite-fetch.exchanges_0_response_json.json"
    ).read_text()
)["parts"][0]


class _DrawnSearch:
    """data-mcp's `resolve_definition`: each call recorded, answered with the recorded
    part describing the dataset `stored`."""

    def __init__(self, stored: str) -> None:
        self.stored = stored
        self.posted: list[dict[str, Any]] = []

    async def call_tool(self, *, op: str, arguments: Any, on_progress: Any = None) -> Any:
        del op, on_progress
        self.posted.append(dict(arguments))
        part = {**_V2_DRAWN_PART, "dataset": {"id": self.stored}}
        return ToolCallResult(is_error=False, meta={SEARCH_ANSWER_META_KEY: {"parts": [part]}})


async def test_a_changed_cards_retrieval_is_read_as_the_dataset_route_5_stored() -> None:
    """The retrieval a change of years or places drew is the dataset route 5 stored for
    the card's scope (`read_as_stored`), so it is read again by its own id, with no
    edit."""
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
    """A describe answering another dataset than the retrieval the card drew leaves the
    turn with no reading of it."""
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
    """A card a change of a default's series redrew draws a copy whose definition the
    turn keeps off its record. A unit change reads that definition from route 6 and
    carries the copy's places onto the spec in the new unit, so the change posts its
    edit instead of refusing the card."""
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
    """With no definition of the card's spec on record, a copy route 5 stored for an
    edit of that spec setting places alone is the spec over those places, so its years
    serve the card and no second edit is posted for them."""
    stored = identity_v2.made(roles={"provider": ["country/DEU"], "recipient": ["country/UGA"]})
    copy = WindowedPin(spec_id="spec_" + "1" * 32, identity=stored, windowed_from=SPEC, block={})
    places = {"origin": ["country/DEU"], "destination": ["country/UGA"]}

    assert (reads_._placed_copy(copy, edit, SPEC, places) is copy) is reused
