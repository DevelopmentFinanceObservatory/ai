"""The agent's turn and its question to the user, on the turn loop over
Postgres: an answered turn, the `ask` node's pause, and what the agent reads
once the user answers.

The real `seed`, `orchestrate` and `ask` nodes run in a test-only graph that
ends where they end (`tests.support.graph.graph_turns.opening_graph`), the orchestrator on
its real tools over a scripted Gemini client.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from data_mcp.refusals.codes import ToolErrorCode
from google.genai import types
from harness.agents.orchestrator.run import ToolsAnswered
from harness.agents.planner.call import _picks
from harness.cards.records.text import SearchReading
from harness.cards.units.offer import unit_offer
from harness.graph.nodes.approve import offer
from harness.graph.nodes.orchestrate import answer_replies, ask_node, orchestrate_node
from harness.pipeline.prices import prices_slot, unit_slot
from harness.plan.model.decisions import Decision, DecisionFixes, ResolvedBy
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import DatasetRequirement, Entity, Unit
from harness.plan.terms.records import Period
from harness.turn.loop import Outcome
from harness.turn.node import NodeCtx, StopScope, TurnKey
from harness.turn.slots.asks import AskQuestion, ask_questions
from harness.turn.slots.keys import ORCHESTRATOR_SEARCHES_KEY, ORCHESTRATOR_SPECS_KEY
from harness.turn.slots.units import (
    ServedUnit,
    card_unit_offers,
    open_parts,
    prices_forms,
    settle_unit,
    spec_price_decision,
    unit_reads,
    unit_settled,
    units_served,
    user_prices,
)
from harness.turn.transcript import Transcript
from harness.wire.units import UnitChoice
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted_genai import call_part, reply, text_part
from testkit.harness.scripted_tools import scripted_orchestrator
from testkit.harness.turn_driver import ScriptedModels, SegmentRun, TurnDriver, scripted_models

from ..support.graph.graph_turns import (
    agent_read,
    given,
    no_carried,
    opening_graph,
    opening_nodes,
    visited,
)
from ..support.graph.orchestrate_ask import (
    AID,
    BOTH_BASES,
    FK_GROSS,
    FRANCE_KENYA,
    OTHER,
    UnitSearch,
    open_reading,
    other_window,
)


async def _turn(
    engine: AsyncEngine,
    message: str,
    *script: types.Part,
    specs: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    definition_surface: Any = None,
) -> tuple[TurnDriver, SegmentRun, ScriptedModels]:
    """Run turn `message` to its first pause or its end, the agent answering
    each call with the next part of `script`, after a `given` node hands the
    turn `specs` and `state`. A unit answer re-reads its parts through
    `definition_surface`."""
    models = scripted_models(orchestrator=[reply(part) for part in script])
    nodes = opening_nodes(scripted_orchestrator(), models, definition_surface=definition_surface)
    before = given(specs=specs, state=state) if specs or state else None
    driver = TurnDriver(engine, graph=opening_graph(nodes, before=before))
    run = await driver.turn(message)
    return driver, run, models


def _ask_user(questions: Sequence[Mapping[str, Any]]) -> types.Part:
    return call_part("ask_user", {"questions": list(questions)})


async def test_an_answered_turn_ends_after_the_agent_without_a_pause(
    pg_engine: AsyncEngine,
) -> None:
    _, run, models = await _turn(
        pg_engine, "Kenya's GDP in 2020?", text_part("Kenya's GDP was $101 billion in 2020.")
    )

    assert agent_read(models.orchestrator.requests[0]).count("Kenya's GDP in 2020?") == 1
    assert run.outcome is Outcome.DONE
    assert visited(run.events) == ["seed", "orchestrate"]


_CONGO = {
    "question": "Which Congo?",
    "options": [{"label": "Republic of the Congo"}, {"label": "DR Congo"}],
}
_SETTLED = "Each answered choice is settled. Do not ask it again."


def _answers(**answers: dict[str, Any]) -> dict[str, Any]:
    """The `ask` pause's answer: one answer per question id."""
    return {"answers": answers}


async def test_ask_pauses_with_generated_option_ids_and_hands_the_choice_back_in_words(
    pg_engine: AsyncEngine,
) -> None:
    driver, paused, models = await _turn(
        pg_engine,
        "GDP of Congo?",
        _ask_user([_CONGO]),
        text_part("The Republic of the Congo's GDP was $15.7 billion in 2024."),
    )

    pause = paused.pause
    assert pause.kind == "ask"
    assert pause.payload == {
        "questions": [
            {
                "id": "q1",
                "question": "Which Congo?",
                "candidates": [
                    {"spec_id": "o1", "label": "Republic of the Congo"},
                    {"spec_id": "o2", "label": "DR Congo"},
                ],
            }
        ]
    }
    resumed_run = await driver.answer(_answers(q1={"kind": "option", "spec_id": "o1"}), to=pause)

    resumed = agent_read(models.orchestrator.requests[-1])
    assert "GDP of Congo?" in resumed
    assert (
        f"You asked the user: Which Congo?\nThe user chose: Republic of the Congo\n{_SETTLED}"
        in resumed
    )
    assert resumed_run.outcome is Outcome.DONE


_GROSS, _NET = "spec_" + "a" * 32, "spec_" + "c" * 32


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            _answers(q1={"kind": "option", "spec_id": _NET}, q2={"kind": "skipped"}),
            [
                f"1. How should aid be counted? The user chose: net disbursements ({_NET})",
                "2. In which prices? The user left this to you. Go on with Current US dollars.",
                _SETTLED,
            ],
        ),
        (
            _answers(
                q1={"kind": "option", "spec_id": "o3"},
                q2={"kind": "text", "text": "2015 dollars"},
            ),
            [
                "1. How should aid be counted? The user chose: Either",
                "2. In which prices? The user answered in their own words: 2015 dollars",
                _SETTLED,
            ],
        ),
        (
            _answers(q2={"kind": "option", "spec_id": "o2"}),
            [
                "1. How should aid be counted? The user left this to you. Go on with "
                "gross disbursements.",
                "2. In which prices? The user chose: Constant 2023 US dollars",
                _SETTLED,
            ],
        ),
        (
            {"skip": True},
            [
                "1. How should aid be counted?",
                "2. In which prices?",
                "The user skipped the questions. Do not answer them",
            ],
        ),
    ],
    ids=["count_and_skipped", "other_and_free_text", "unanswered", "dismissed"],
)
async def test_several_questions_pause_together_and_each_answer_is_handed_back(
    pg_engine: AsyncEngine, answer: dict[str, Any], expected: list[str]
) -> None:
    block = {
        "spec_id": _GROSS,
        "resolved": {
            "measure_label": "gross disbursements",
            "alternative_measures": [
                {"label": "net disbursements", "axis": "what", "definition": {"spec_id": _NET}}
            ],
        },
    }
    driver, paused, models = await _turn(
        pg_engine,
        "Aid from France to Kenya?",
        _ask_user(
            [
                {
                    "question": "How should aid be counted?",
                    "options": [
                        {"label": "gross disbursements", "spec_id": _GROSS},
                        {"label": "net disbursements", "spec_id": _NET},
                        {"label": "Either"},
                    ],
                },
                {
                    "question": "In which prices?",
                    "options": [
                        {"label": "Current US dollars"},
                        {"label": "Constant 2023 US dollars"},
                    ],
                },
            ]
        ),
        text_part("Done."),
        specs={_GROSS: block},
    )

    pause = paused.pause
    assert pause.message == "How should aid be counted?"
    assert pause.payload["questions"] == [
        {
            "id": "q1",
            "question": "How should aid be counted?",
            "candidates": [
                {"spec_id": _GROSS, "label": "gross disbursements"},
                {"spec_id": _NET, "label": "net disbursements"},
                {"spec_id": "o3", "label": "Either"},
            ],
        },
        {
            "id": "q2",
            "question": "In which prices?",
            "candidates": [
                {"spec_id": "o1", "label": "Current US dollars"},
                {"spec_id": "o2", "label": "Constant 2023 US dollars"},
            ],
        },
    ]
    resumed = await driver.answer(answer, to=pause)

    assert "\n".join(["You asked the user:", *expected]) in agent_read(
        models.orchestrator.requests[-1]
    )
    assert resumed.outcome is Outcome.DONE


# The net count the France-Kenya block offers (`resolved.alternative_measures`).
_FK_NET = "spec_c67524ce5da3bfd4d94994a76c560b28"


_USD_BLOCK_UNIT = {
    "basis": "fallback",
    "ref": "CurrencyUSD",
    "label": "US Dollar",
    "currency": "USD",
}


def _usd_block(spec_id: str) -> dict[str, Any]:
    """A spec block in current US dollars, so its prices are open over several years."""
    return {
        "spec_id": spec_id,
        "resolved": {
            "facets": {"unit": _USD_BLOCK_UNIT},
            **BOTH_BASES,
        },
    }


_CONSTANT = "spec_" + "d" * 32
# The offer of a part whose Search converts it into US dollars, current or
# constant at a base year from 2000 to 2023 (`_BOTH_BASES`).
_USD_OFFER = {
    "currencies": [
        {
            "code": "USD",
            "name": "US dollars",
            "prices": ["current", "constant"],
            "base_year_min": 2000,
            "base_year_max": 2023,
        }
    ],
    "presets": ["USD"],
    "start": {"currency": "USD", "prices": "constant", "base_year": 2023},
}


async def test_a_part_converted_takes_a_unit_question_and_one_with_a_constant_reading_two_options(
    pg_engine: AsyncEngine,
) -> None:
    """Two parts whose prices are open. Search serves aid in constant prices
    only as another reading, so its question offers that reading and the
    part's own. Search converts GDP, so its question offers units, and a unit
    the part is served in needs no new search."""
    aid_block = {
        "spec_id": _GROSS,
        "resolved": {
            "facets": {"unit": _USD_BLOCK_UNIT},
            "price_bases": [
                {"prices": "current", "via": "served"},
                {"prices": "constant", "via": "alternative"},
            ],
        },
    }
    driver, paused, models = await _turn(
        pg_engine,
        "Aid and GDP, 2018-2022?",
        _ask_user(
            [
                {"question": "Aid in which prices?", "unit_of": _GROSS},
                {"question": "GDP in which prices?", "unit_of": OTHER},
            ]
        ),
        text_part("Done."),
        specs={_GROSS: aid_block, _CONSTANT: {"spec_id": _CONSTANT}, OTHER: _usd_block(OTHER)},
        state={
            ORCHESTRATOR_SEARCHES_KEY: [
                open_reading(
                    _GROSS, other_prices=[{"spec_id": _CONSTANT, "label": "constant prices"}]
                ),
                open_reading(OTHER, text="GDP"),
            ]
        },
    )

    pause = paused.pause
    assert pause.payload["questions"] == [
        {
            "id": "q1",
            "question": "Aid in which prices?",
            "candidates": [
                {"spec_id": "o1", "label": "current prices", "part": _GROSS, "prices": "current"},
                {
                    "spec_id": _CONSTANT,
                    "label": "constant prices",
                    "part": _GROSS,
                    "prices": "constant",
                },
            ],
        },
        {
            "id": "q2",
            "question": "GDP in which prices?",
            "candidates": [],
            "unit": {"parts": [OTHER], "offer": _USD_OFFER},
        },
    ]
    await driver.answer(
        _answers(
            q1={"kind": "option", "spec_id": _CONSTANT},
            q2={"kind": "unit", "currency": "USD", "prices": "current"},
        ),
        to=pause,
    )

    asked = agent_read(models.orchestrator.requests[-1])
    assert f"1. Aid in which prices? The user chose: constant prices ({_CONSTANT})" in asked
    assert (
        "2. GDP in which prices? The user chose current US dollars. "
        f"GDP ({OTHER}) is served in current US dollars: fetch it as it stands." in asked
    )


@pytest.mark.parametrize(
    ("answer", "lead", "words", "base_year"),
    [
        (
            _answers(
                q1={"kind": "unit", "currency": "USD", "prices": "constant", "base_year": 2020}
            ),
            "The user chose constant 2020 US dollars.",
            "constant 2020 US dollars",
            2020,
        ),
        (
            {"skip": True},
            "The user left this to you: go on in constant 2023 US dollars.",
            "constant 2023 US dollars",
            2023,
        ),
    ],
    ids=["answered", "skipped"],
)
async def test_a_unit_answer_reads_each_part_it_covers_again_in_that_unit(
    pg_engine: AsyncEngine, answer: dict[str, Any], lead: str, words: str, base_year: int
) -> None:
    """A unit question covers its part and the part measuring the same thing
    over other years. Its answer, or a skip, which goes on with the unit the
    chips started on, re-reads both through Search in that unit, and the agent
    is told which spec_ids to fetch."""
    search = UnitSearch()
    driver, paused, models = await _turn(
        pg_engine,
        "Aid to Kenya to 2014 and since 2018?",
        _ask_user([{"question": "In which prices?", "unit_of": FK_GROSS}]),
        text_part("Done."),
        specs={FK_GROSS: FRANCE_KENYA, OTHER: other_window()},
        state={
            ORCHESTRATOR_SEARCHES_KEY: [
                open_reading(FK_GROSS, text=AID),
                open_reading(OTHER, text=AID),
            ]
        },
        definition_surface=search,
    )
    (question,) = paused.pause.payload["questions"]
    assert question["unit"] == {"parts": [FK_GROSS, OTHER], "offer": _USD_OFFER}

    resumed = await driver.answer(answer, to=paused.pause)

    assert resumed.outcome is Outcome.DONE
    unit = {"currency": "USD", "prices": "constant", "base_year": base_year}
    assert [(posted["base"], posted["set"]["unit"]) for posted in search.posted] == [
        (FK_GROSS, unit),
        (OTHER, unit),
    ]
    expected = " ".join(
        [
            lead,
            *(
                f"Search read {AID} in {words} as {search.stored(posted)}: fetch it in place of "
                f"{part}."
                for posted, part in zip(search.posted, (FK_GROSS, OTHER), strict=True)
            ),
        ]
    )
    asked = agent_read(models.orchestrator.requests[-1])
    assert f"You asked the user: In which prices?\n{expected}\n{_SETTLED}" in asked


@pytest.mark.parametrize(
    ("unit", "refusal"),
    [
        ({"currency": "USD", "prices": "current"}, None),
        ({"currency": "USD", "prices": "constant", "base_year": 2023}, None),
        (
            {"currency": "USD", "prices": "constant", "base_year": 2023},
            {"code": "requested_option_unavailable"},
        ),
    ],
    ids=["served", "read-again", "refused"],
)
async def test_a_part_the_user_settled_the_unit_of_lists_no_open_prices_and_is_not_asked_again(
    pg_engine: AsyncEngine, unit: dict[str, Any], refusal: dict[str, object] | None
) -> None:
    """A unit answer settles the part it covers, whether the part is served
    in that unit, Search re-reads it in that unit or Search refuses the unit.
    The part's prices close, and a second unit question on it is refused."""
    state = {ORCHESTRATOR_SEARCHES_KEY: [open_reading(FK_GROSS, text=AID)]}
    specs = {FK_GROSS: FRANCE_KENYA}
    driver, paused, models = await _turn(
        pg_engine,
        "Aid to Kenya since 2018?",
        _ask_user([{"question": "In which prices?", "unit_of": FK_GROSS}]),
        _ask_user([{"question": "And again?", "unit_of": FK_GROSS}]),
        text_part("Done."),
        specs=specs,
        state=state,
        definition_surface=UnitSearch(refusal=refusal),
    )

    resumed = await driver.answer(_answers(q1={"kind": "unit", **unit}), to=paused.pause)

    assert resumed.outcome is Outcome.DONE
    refused = [
        str(part.function_response.response)
        for content in models.orchestrator.requests[-1].content_list
        for part in content.parts or []
        if part.function_response is not None and part.function_response.name == "ask_user"
    ]
    assert [
        f"asks the unit of {FK_GROSS}, which lists no `open_prices` this turn" in r for r in refused
    ] == [False, True]


def test_a_settled_part_is_closed_to_the_prices_gate() -> None:
    """Control for the row above: the same part is open until it is settled."""
    state: dict[str, Any] = {
        ORCHESTRATOR_SEARCHES_KEY: [open_reading(FK_GROSS, text=AID)],
        ORCHESTRATOR_SPECS_KEY: {FK_GROSS: FRANCE_KENYA},
    }
    assert list(open_parts(state)) == [FK_GROSS]
    assert prices_forms(state) == {FK_GROSS: "unit"}

    settle_unit(state, FK_GROSS)

    assert open_parts(state) == {}
    assert prices_forms(state) == {}


async def test_a_unit_search_does_not_serve_is_handed_back_to_fetch_as_served(
    pg_engine: AsyncEngine,
) -> None:
    """A unit Search refuses ends no turn: the agent is told to fetch the part
    in the unit it is served in and to say so."""
    search = UnitSearch(refusal={"code": "requested_option_unavailable"})
    driver, paused, models = await _turn(
        pg_engine,
        "Aid to Kenya since 2018?",
        _ask_user([{"question": "In which prices?", "unit_of": FK_GROSS}]),
        text_part("Done."),
        specs={FK_GROSS: FRANCE_KENYA},
        state={ORCHESTRATOR_SEARCHES_KEY: [open_reading(FK_GROSS, text=AID)]},
        definition_surface=search,
    )

    resumed = await driver.answer(
        _answers(q1={"kind": "unit", "currency": "USD", "prices": "constant", "base_year": 2023}),
        to=paused.pause,
    )

    assert resumed.outcome is Outcome.DONE
    assert len(search.posted) == 1
    assert (
        f"The user chose constant 2023 US dollars. Search could not serve constant 2023 US "
        f"dollars for {AID}: Search cannot serve {AID} in that unit. Fetch {FK_GROSS} as "
        "served, in current US dollars, and say so."
    ) in agent_read(models.orchestrator.requests[-1])


async def test_a_count_picked_beside_a_unit_answer_is_read_again_in_that_unit(
    pg_engine: AsyncEngine,
) -> None:
    """The user picks the net count and constant prices in one pause: Search
    re-reads the net count, not the gross count the unit question named."""
    search = UnitSearch()
    driver, paused, models = await _turn(
        pg_engine,
        "Aid to Kenya since 2018?",
        _ask_user(
            [
                {
                    "question": "How should aid be counted?",
                    "options": [
                        {"label": "gross disbursements", "spec_id": FK_GROSS},
                        {"label": "net disbursements", "spec_id": _FK_NET},
                    ],
                },
                {"question": "In which prices?", "unit_of": FK_GROSS},
            ]
        ),
        text_part("Done."),
        specs={FK_GROSS: FRANCE_KENYA},
        state={ORCHESTRATOR_SEARCHES_KEY: [open_reading(FK_GROSS, text=AID)]},
        definition_surface=search,
    )

    await driver.answer(
        _answers(
            q1={"kind": "option", "spec_id": _FK_NET},
            q2={"kind": "unit", "currency": "USD", "prices": "constant", "base_year": 2023},
        ),
        to=paused.pause,
    )

    (posted,) = search.posted
    assert posted == {
        "base": _FK_NET,
        "set": {"unit": {"currency": "USD", "prices": "constant", "base_year": 2023}},
    }
    assert (
        f"Search read {AID} in constant 2023 US dollars as {search.stored(posted)}: fetch it in "
        f"place of {_FK_NET}."
    ) in agent_read(models.orchestrator.requests[-1])


async def test_a_count_read_again_in_a_unit_keeps_the_part_s_roles_and_no_pair_note(
    pg_engine: AsyncEngine,
) -> None:
    """The net count re-read beside a unit answer is stored with the roles the
    gross part's reading asked for. The block lists the net count only in
    constant prices, and the hand-back carries no note telling the agent to
    search for the count's prices: code has read them. Both counts are
    settled."""
    del pg_engine
    search = UnitSearch()
    block = copy.deepcopy(FRANCE_KENYA)
    (net,) = block["resolved"]["alternative_measures"]
    for value in net["measure_axis_values"]:
        if value["axis"] == "measurementQualifier":
            value["value"] = {"ref": "RealValue", "label": "RealValue"}
    reading = SearchReading.model_validate(
        open_reading(FK_GROSS, text=AID) | {"asked_roles": ["donor", "recipient"]}
    )
    state: dict[str, Any] = {
        ORCHESTRATOR_SPECS_KEY: {FK_GROSS: block},
        ORCHESTRATOR_SEARCHES_KEY: [reading.model_dump(mode="json")],
    }
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": "Aid to Kenya since 2018?"},
        state=state,
        transcript=Transcript(),
        emit=lambda event: None,
        stop=StopScope(),
    )
    questions = [
        {
            "question": "How should aid be counted?",
            "options": [
                {"label": "gross disbursements", "spec_id": FK_GROSS},
                {"label": "net disbursements", "spec_id": _FK_NET},
            ],
        },
        {"question": "In which prices?", "unit_of": FK_GROSS},
    ]
    answer = _answers(
        q1={"kind": "option", "spec_id": _FK_NET},
        q2={"kind": "unit", "currency": "USD", "prices": "constant", "base_year": 2023},
    )
    node = ask_node(definition_surface=search)
    assert node.resume is not None

    handed = await node.resume(ctx, {"questions": questions}, answer)

    (posted,) = search.posted
    read_as = search.stored(posted)
    stored = [r for r in state[ORCHESTRATOR_SEARCHES_KEY] if r["spec_id"] == read_as]
    assert [tuple(r["asked_roles"]) for r in stored] == [("donor", "recipient")]
    assert "search once for that reading" not in handed.output["text"]
    assert {FK_GROSS, _FK_NET} <= set(unit_settled(state))
    assert unit_reads(state) == {FK_GROSS: [read_as]}
    assert units_served(state)[FK_GROSS].spec_id == read_as


async def test_a_count_refused_a_unit_is_fetched_in_the_unit_the_count_is_served_in() -> None:
    """The net count picked beside a unit answer is served in current euros,
    the gross part in current US dollars, and Search refuses the chosen unit
    for the net count. The agent is told to fetch the net count as served in
    euros, the unit plan admission holds the part to."""
    search = UnitSearch(refusal={"code": "requested_option_unavailable"})
    block = copy.deepcopy(FRANCE_KENYA)
    (net,) = block["resolved"]["alternative_measures"]
    net["definition"]["identity"]["facets"] = {
        "unit": {"request": {"currency": "EUR", "prices": "current"}}
    }
    state: dict[str, Any] = {
        ORCHESTRATOR_SPECS_KEY: {FK_GROSS: block},
        ORCHESTRATOR_SEARCHES_KEY: [open_reading(FK_GROSS, text=AID)],
    }
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": "Aid to Kenya since 2018?"},
        state=state,
        transcript=Transcript(),
        emit=lambda event: None,
        stop=StopScope(),
    )
    questions = [
        {
            "question": "How should aid be counted?",
            "options": [
                {"label": "gross disbursements", "spec_id": FK_GROSS},
                {"label": "net disbursements", "spec_id": _FK_NET},
            ],
        },
        {"question": "In which prices?", "unit_of": FK_GROSS},
    ]
    answer = _answers(
        q1={"kind": "option", "spec_id": _FK_NET},
        q2={"kind": "unit", "currency": "USD", "prices": "constant", "base_year": 2023},
    )
    node = ask_node(definition_surface=search)
    assert node.resume is not None

    handed = await node.resume(ctx, {"questions": questions}, answer)

    assert units_served(state)[FK_GROSS] == ServedUnit(
        spec_id=_FK_NET,
        unit=Unit(currency="EUR", prices="current"),
        group=FK_GROSS,
        chosen=Unit(currency="USD", prices="constant", base_year=2023),
    )
    assert f"Fetch {_FK_NET} as served, in current EUR, and say so." in handed.output["text"]


@pytest.mark.parametrize(
    ("unit", "refusal", "served"),
    [
        ({"currency": "USD", "prices": "current"}, None, {"currency": "USD", "prices": "current"}),
        (
            {"currency": "USD", "prices": "constant", "base_year": 2020},
            None,
            {"currency": "USD", "prices": "constant", "base_year": 2020},
        ),
        (
            {"currency": "EUR", "prices": "constant", "base_year": 2020},
            {"code": "requested_option_unavailable"},
            {"currency": "USD", "prices": "current"},
        ),
    ],
    ids=["served", "read-again", "refused"],
)
async def test_a_unit_answer_records_the_series_fetched_and_the_unit_it_is_served_in(
    unit: dict[str, Any], refusal: dict[str, object] | None, served: dict[str, Any]
) -> None:
    """The part is served in the chosen unit, re-read in it, or refused it by
    Search. The `ask` node records the series the agent fetches for the part
    and the unit that series is served in: the chosen unit, or, when Search
    refused it, the unit the part is served in, so plan admission holds the
    plan to what the agent fetches (`harness.agents.planner.call.prices_chosen`)."""
    search = UnitSearch(refusal=refusal)
    state: dict[str, Any] = {
        ORCHESTRATOR_SPECS_KEY: {FK_GROSS: FRANCE_KENYA},
        ORCHESTRATOR_SEARCHES_KEY: [open_reading(FK_GROSS, text=AID)],
    }
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": "Aid to Kenya since 2018?"},
        state=state,
        transcript=Transcript(),
        emit=lambda event: None,
        stop=StopScope(),
    )
    node = ask_node(definition_surface=search)
    assert node.resume is not None

    await node.resume(
        ctx,
        {"questions": [{"question": "In which prices?", "unit_of": FK_GROSS}]},
        _answers(q1={"kind": "unit", **unit}),
    )

    fetched = search.stored(search.posted[0]) if search.posted and refusal is None else FK_GROSS
    assert units_served(state) == {
        FK_GROSS: ServedUnit(
            spec_id=fetched,
            unit=Unit.model_validate(served),
            group=FK_GROSS,
            chosen=Unit.model_validate(unit),
        )
    }
    # The series fetched is a reading on record with its block, which the
    # planner's entry shows it (`harness.agents.host.adapter`'s pin sources).
    assert fetched in state[ORCHESTRATOR_SPECS_KEY]
    assert fetched in [reading["spec_id"] for reading in state[ORCHESTRATOR_SEARCHES_KEY]]
    # The unit the part is served in after the pick is the user's decision
    # on the part and the series fetched, which no fetch's default replaces.
    # A unit Search refused decides nothing.
    kept = UnitChoice.model_validate(served).model_dump(mode="json", exclude_none=True)
    assert {spec: spec_price_decision(state, spec) for spec in {FK_GROSS, fetched}} == {
        spec: None
        if refusal is not None
        else {"unit": kept, "route": None, "sibling": None, "source": "user", "reason": None}
        for spec in {FK_GROSS, fetched}
    }


_STARTED = {
    "unit": {"currency": "USD", "prices": "constant", "base_year": 2023},
    "route": "unit_request",
    "sibling": None,
    "source": "default",
    "reason": None,
}


@pytest.mark.parametrize(
    ("answers", "others", "decision"),
    [
        ({"skip": True}, True, _STARTED),
        ({"skip": True}, False, _STARTED),
        (_answers(q1={"kind": "text", "text": "the usual ones"}), True, _STARTED),
    ],
    ids=["dismissed-with-another-question", "skipped-alone", "free-text"],
)
async def test_a_unit_question_left_to_the_agent_decides_its_start_unit(
    answers: dict[str, Any], others: bool, decision: dict[str, Any] | None
) -> None:
    """A unit question skipped, alone or with the whole pause holding it and
    another question, or answered in words, leaves the unit to the agent,
    which goes on in the question's start unit: the part is re-read in it,
    and that is the harness's decision on its prices (`default`)."""
    search = UnitSearch()
    state: dict[str, Any] = {
        ORCHESTRATOR_SPECS_KEY: {FK_GROSS: FRANCE_KENYA},
        ORCHESTRATOR_SEARCHES_KEY: [open_reading(FK_GROSS, text=AID)],
    }
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": "Aid to Kenya since 2018?"},
        state=state,
        transcript=Transcript(),
        emit=lambda event: None,
        stop=StopScope(),
    )
    node = ask_node(definition_surface=search)
    assert node.resume is not None
    years = {"question": "Which years?", "options": [{"label": "All"}, {"label": "Latest"}]}

    await node.resume(
        ctx,
        {
            "questions": [
                {"question": "In which prices?", "unit_of": FK_GROSS},
                *([years] if others else []),
            ]
        },
        answers,
    )

    assert (search.posted != []) is (decision is not None)
    assert spec_price_decision(state, FK_GROSS) == decision


_CONSTANT_2023_UNIT = {"currency": "USD", "prices": "constant", "base_year": 2023}


@pytest.mark.parametrize(
    ("picked", "constant_held", "unit"),
    [
        ("o1", True, {"currency": "USD", "prices": "current"}),
        (_CONSTANT, True, _CONSTANT_2023_UNIT),
        (_CONSTANT, False, _CONSTANT_2023_UNIT),
        ("o3", True, None),
    ],
    ids=["current", "constant", "constant-read-off-the-part", "constant-naming-no-reading"],
)
async def test_an_answered_options_prices_question_decides_its_part_and_the_reading_picked(
    picked: str, constant_held: bool, unit: dict[str, Any] | None
) -> None:
    """Search serves aid in constant prices only as another reading, so its
    prices question offers that reading and the part's own. A pick of either
    is the user's decision on the part, and on the constant reading picked,
    in the unit the option offers: current US dollars for the part's own
    prices, constant 2023 US dollars for the constant reading, read off its
    block or, with none held, off the part's other measures. An option in
    words of constant prices that offers none of them decides nothing."""
    constant = {
        "spec_id": _CONSTANT,
        "definition": {
            "spec_id": _CONSTANT,
            "identity": {"facets": {"unit": {"state": "value", "ref": "ConstantUSD_2023"}}},
        },
    }
    block = {
        "spec_id": _GROSS,
        "resolved": {
            "facets": {"unit": _USD_BLOCK_UNIT},
            "price_bases": [
                {"prices": "current", "via": "served"},
                {"prices": "constant", "via": "alternative"},
            ],
            "alternative_measures": [{"definition": constant["definition"]}],
        },
    }
    held_constant = {
        **constant,
        "resolved": {"facets": {"unit": {"ref": "ConstantUSD_2023", "currency": "USD"}}},
    }
    state: dict[str, Any] = {
        ORCHESTRATOR_SPECS_KEY: {
            _GROSS: block,
            **({_CONSTANT: held_constant} if constant_held else {}),
        },
        ORCHESTRATOR_SEARCHES_KEY: [
            open_reading(_GROSS, other_prices=[{"spec_id": _CONSTANT, "label": "constant prices"}])
        ],
    }
    assert prices_forms(state) == {_GROSS: "options"}
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": "Aid since 2018?"},
        state=state,
        transcript=Transcript(),
        emit=lambda event: None,
        stop=StopScope(),
    )
    node = ask_node(definition_surface=UnitSearch())
    assert node.resume is not None

    await node.resume(
        ctx,
        {
            "questions": [
                {
                    "question": "Aid in which prices?",
                    "unit_of": _GROSS,
                    "options": [
                        {"label": "current prices"},
                        {"label": "constant prices", "spec_id": _CONSTANT},
                        {"label": "Constant prices"},
                    ],
                }
            ]
        },
        _answers(q1={"kind": "option", "spec_id": picked}),
    )

    decided = {spec: spec_price_decision(state, spec) for spec in (_GROSS, _CONSTANT)}
    expected = {
        _GROSS: unit,
        _CONSTANT: unit if picked == _CONSTANT else None,
    }
    assert {spec: (d or {}).get("unit") for spec, d in decided.items()} == expected
    assert {(d or {}).get("source") for d in decided.values() if d is not None} <= {"user"}


_CURRENT_UNIT = {"currency": "USD", "prices": "current"}


@pytest.mark.parametrize("held", [False, True], ids=["undecided", "user-pick-held"])
@pytest.mark.parametrize(
    ("answers", "others", "lead", "unit"),
    [
        ({"skip": True}, True, [], _CURRENT_UNIT),
        (_answers(q1={"kind": "skipped"}), False, [], _CURRENT_UNIT),
        (_answers(q1={"kind": "text", "text": "whichever"}), False, [], None),
        ({"skip": True}, True, [{"label": "Whatever the source uses"}], None),
    ],
    ids=["whole-pause-skipped", "skipped", "free-text", "first-option-unpriced"],
)
async def test_a_prices_question_skipped_decides_its_first_option(
    answers: dict[str, Any],
    others: bool,
    lead: list[dict[str, Any]],
    unit: dict[str, Any] | None,
    held: bool,
) -> None:
    """The user skips a prices question on aid, alone or with the whole
    pause holding it and another question. The agent goes on with the
    question's first option, current prices, and that is the harness's
    decision on the part's prices (`default`), in current US dollars,
    unless the user's own pick is held. An answer in words decides nothing,
    since the agent acts on the user's words, and nor does a skip whose
    first option offers no prices."""
    block = {
        "spec_id": _GROSS,
        "resolved": {
            "facets": {"unit": _USD_BLOCK_UNIT},
            "price_bases": [
                {"prices": "current", "via": "served"},
                {"prices": "constant", "via": "alternative"},
            ],
        },
    }
    state: dict[str, Any] = {
        ORCHESTRATOR_SPECS_KEY: {_GROSS: block},
        ORCHESTRATOR_SEARCHES_KEY: [
            open_reading(_GROSS, other_prices=[{"spec_id": _CONSTANT, "label": "constant prices"}])
        ],
    }
    if held:
        user_prices(state, [_GROSS], _CONSTANT_2023_UNIT)
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": "Aid since 2018?"},
        state=state,
        transcript=Transcript(),
        emit=lambda event: None,
        stop=StopScope(),
    )
    node = ask_node(definition_surface=UnitSearch())
    assert node.resume is not None
    years = {"question": "Which years?", "options": [{"label": "All"}, {"label": "Latest"}]}

    await node.resume(
        ctx,
        {
            "questions": [
                {
                    "question": "Aid in which prices?",
                    "unit_of": _GROSS,
                    "options": [
                        *lead,
                        {"label": "current prices"},
                        {"label": "constant prices", "spec_id": _CONSTANT},
                    ],
                },
                *([years] if others else []),
            ]
        },
        answers,
    )

    decision = spec_price_decision(state, _GROSS) or {}
    assert (decision.get("source"), decision.get("unit")) == (
        ("user", _CONSTANT_2023_UNIT)
        if held
        else ("default", unit)
        if unit is not None
        else (None, None)
    )


async def test_a_unit_answer_records_each_part_under_the_question_s_lead_part() -> None:
    """A unit question covers its part and the part measuring the same thing
    over other years. Each part's record names the question's lead part as
    its group, so the parts' prices are one decision on the plan, and the
    plan card's row for it offers what both series the plan pins for them
    convert into, starting on the unit the plan states. A part's own prices
    row offers no unit."""
    search = UnitSearch()
    state: dict[str, Any] = {
        ORCHESTRATOR_SPECS_KEY: {FK_GROSS: FRANCE_KENYA, OTHER: other_window()},
        ORCHESTRATOR_SEARCHES_KEY: [
            open_reading(FK_GROSS, text=AID),
            open_reading(OTHER, text=AID),
        ],
    }
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": "Aid to Kenya to 2014 and since 2018?"},
        state=state,
        transcript=Transcript(),
        emit=lambda event: None,
        stop=StopScope(),
    )
    node = ask_node(definition_surface=search)
    assert node.resume is not None

    await node.resume(
        ctx,
        {"questions": [{"question": "In which prices?", "unit_of": FK_GROSS}]},
        _answers(q1={"kind": "unit", "currency": "USD", "prices": "constant", "base_year": 2020}),
    )

    assert {part: served.group for part, served in units_served(state).items()} == {
        FK_GROSS: FK_GROSS,
        OTHER: FK_GROSS,
    }
    row, own = unit_slot(FK_GROSS), prices_slot(OTHER)
    usd_2020 = Unit(currency="USD", prices="constant", base_year=2020)
    state["plan"] = Plan(
        question=AID,
        decisions=[
            Decision(
                slot=row,
                description="Which prices the figures are in.",
                options=("current prices", "constant 2020 prices in USD"),
                chosen="constant 2020 prices in USD",
                resolved_by=ResolvedBy.USER,
                rationale="The user chose constant 2020 prices in USD.",
                fixes=DecisionFixes(prices="constant"),
            )
        ],
        evidence_requirements=[
            DatasetRequirement(
                id=f"r{index}",
                decision_ids=[row],
                measure=AID,
                entities=[Entity(name="Kenya", role="recipient")],
                period=Period(start=2018, end=2022),
                source_spec_id=served.spec_id,
                unit=usd_2020,
            )
            for index, served in enumerate(units_served(state).values())
        ],
        version=1,
    ).model_dump_json()
    card = offer(ctx, {"decisions": [{"slot": row}, {"slot": own}]}, early_mints=None)
    shared = unit_offer([FRANCE_KENYA, other_window()])
    assert shared is not None
    offers = card_unit_offers(ctx.state, card.payload.get("revision"))
    assert {slot: unit.model_dump(mode="json") for slot, unit in offers.items()} == {
        row: {
            **shared.model_dump(mode="json"),
            "start": {"currency": "USD", "prices": "constant", "base_year": 2020},
        }
    }


def _ask_user_answer(run: SegmentRun) -> dict[str, Any]:
    """The one `ask_user` answer among the turn's events."""
    (answer,) = [
        response.response
        for event in run.events
        if isinstance(event, ToolsAnswered)
        for response in event.answers
        if response.name == "ask_user"
    ]
    assert answer is not None
    return answer


async def test_a_unit_question_whose_parts_share_no_currency_is_refused(
    pg_engine: AsyncEngine,
) -> None:
    """Two windows of one measure, one converted into US dollars and one into
    euros: no unit serves both, so `ask_user` refuses and nothing pauses."""
    euros = other_window()
    (currency,) = euros["resolved"]["unit_conversion"]["currencies"]
    euros["resolved"]["unit_conversion"] = {
        **euros["resolved"]["unit_conversion"],
        "currencies": [{**currency, "code": "EUR", "noun": "euros"}],
    }
    _, run, _ = await _turn(
        pg_engine,
        "Aid to Kenya to 2014 and since 2018?",
        _ask_user([{"question": "In which prices?", "unit_of": FK_GROSS}]),
        text_part("Done."),
        specs={FK_GROSS: FRANCE_KENYA, OTHER: euros},
        state={ORCHESTRATOR_SEARCHES_KEY: [open_reading(FK_GROSS), open_reading(OTHER)]},
    )

    assert run.outcome is Outcome.DONE
    refused = _ask_user_answer(run)
    assert refused["code"] == ToolErrorCode.REQUEST_INVALID.value
    assert "no currency serves both current and constant prices" in refused["refusal"]


async def test_two_prices_questions_on_one_part_are_refused(pg_engine: AsyncEngine) -> None:
    """Two questions pricing one part would let the later answer override the
    earlier one in silence, so `ask_user` refuses the call and nothing pauses."""
    _, run, _ = await _turn(
        pg_engine,
        "Aid, 2018-2022?",
        _ask_user(
            [
                {"question": "Aid in which prices?", "unit_of": _GROSS},
                {"question": "And in which prices again?", "unit_of": _GROSS},
            ]
        ),
        text_part("Done."),
        specs={_GROSS: _usd_block(_GROSS)},
        state={ORCHESTRATOR_SEARCHES_KEY: [open_reading(_GROSS)]},
    )

    assert run.outcome is Outcome.DONE
    refused = _ask_user_answer(run)
    assert refused["code"] == ToolErrorCode.REQUEST_INVALID.value
    assert f"{_GROSS} is priced by more than one question" in refused["refusal"]


@pytest.mark.parametrize("same_measure", [True, False], ids=["two-windows", "two-counts"])
async def test_two_windows_of_one_measure_take_one_prices_question(
    pg_engine: AsyncEngine, same_measure: bool
) -> None:
    """Two readings of one measure over different years are one part, so two
    prices questions on them are refused, and nothing pauses. Two readings of
    different counts each take their own question."""
    other = copy.deepcopy(FRANCE_KENYA)
    other["spec_id"] = other["definition"]["spec_id"] = OTHER
    identity = other["definition"]["identity"]
    if same_measure:
        identity["requested_window"] = {"kind": "range", "start": 2010, "end": 2014}
    else:
        for slot in identity["slots"]:
            if slot["property"] == "nettingBasis":
                slot["binding"]["ref"] = "Net"
    _, run, _ = await _turn(
        pg_engine,
        "Aid to 2014 against since 2018?",
        _ask_user(
            [
                {"question": "Aid to 2014 in which prices?", "unit_of": OTHER},
                {"question": "Aid since 2018 in which prices?", "unit_of": FK_GROSS},
            ]
        ),
        text_part("Done."),
        specs={FK_GROSS: FRANCE_KENYA, OTHER: other},
        state={ORCHESTRATOR_SEARCHES_KEY: [open_reading(FK_GROSS), open_reading(OTHER)]},
    )

    assert (run.outcome is not Outcome.PAUSED) is same_measure
    if same_measure:
        refused = _ask_user_answer(run)
        assert refused["code"] == ToolErrorCode.REQUEST_INVALID.value
        assert "measure one thing over other years" in refused["refusal"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            _answers(q1={"kind": "text", "text": "the big one"}),
            "The user answered in their own words: the big one",
        ),
        ({"skip": True}, "The user skipped the question. Do not answer it"),
    ],
    ids=["answers_text", "dismissed"],
)
async def test_a_free_text_answer_and_a_skip_are_handed_back_as_such(
    pg_engine: AsyncEngine, answer: dict[str, Any], expected: str
) -> None:
    driver, paused, models = await _turn(
        pg_engine, "GDP of Congo?", _ask_user([_CONGO]), text_part("Done.")
    )

    await driver.answer(answer, to=paused.pause)

    assert expected in agent_read(models.orchestrator.requests[-1])


@pytest.mark.parametrize(
    "options",
    [
        ["Republic of the Congo", "DR Congo"],
        [{"label": "Republic of the Congo", "spec_id": None}, {"label": "DR Congo"}],
    ],
    ids=["bare_labels", "options"],
)
@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (_answers(q1={"kind": "option", "spec_id": "o2"}), "The user chose: DR Congo"),
        (
            _answers(q1={"kind": "text", "text": "the big one"}),
            "The user answered in their own words: the big one",
        ),
        ({"skip": True}, "The user skipped the question. Do not answer it"),
    ],
    ids=["pick", "text", "dismissed"],
)
async def test_an_ask_whose_options_the_model_sent_as_bare_labels_resumes(
    pg_engine: AsyncEngine, options: list[Any], answer: dict[str, Any], expected: str
) -> None:
    """Gemini does not hold a call to its declaration, so an `ask_user`
    option can arrive as its bare label; the question pauses and resumes as
    one whose options are objects."""
    driver, paused, models = await _turn(
        pg_engine,
        "GDP of Congo?",
        _ask_user([{"question": "Which Congo?", "options": options}]),
        text_part("Done."),
    )

    resumed = await driver.answer(answer, to=paused.pause)

    assert resumed.outcome is Outcome.DONE
    assert f"You asked the user: Which Congo?\n{expected}" in agent_read(
        models.orchestrator.requests[-1]
    )


@pytest.mark.parametrize("answers", ["plan", "ask_user"])
async def test_an_answer_no_call_waits_on_is_refused_and_not_read_as_a_seed(answers: str) -> None:
    """A hand-back that answers a call finds no conversation of the agent's
    waiting on it: `orchestrate` raises, and records no seed hand-back."""
    models = scripted_models()
    node = orchestrate_node(
        orchestrator=scripted_orchestrator(), model=models.orchestrator_model, carried=no_carried
    )
    state: dict[str, Any] = {}
    ctx = NodeCtx(
        key=TurnKey("user-1", "conv", 1),
        inputs={"message": "Kenya's debt service?"},
        state=state,
        transcript=Transcript(),
        emit=lambda event: None,
        stop=StopScope(),
    )
    hand_back = {"answers": answers, "status": "Reading", "text": "The approved plan ran."}

    with pytest.raises(RuntimeError, match=f"{answers} hand-back"):
        await node.run(ctx, hand_back)
    assert state == {}
    assert models.orchestrator.requests == []


def test_a_multi_select_question_is_asked_and_answered_by_its_labels() -> None:
    """A `multi_select` question's pause entry says so, its candidates are the
    labels under `o{n}` ids, and several ticks read back as the labels joined
    by "; ". The planner's readers of picks match `kind == "option"` only, so a
    label-only multi pick elects nothing."""
    question = AskQuestion.model_validate(
        {
            "question": "Which sectors?",
            "multi_select": True,
            "options": [{"label": "Health"}, {"label": "Education"}, {"label": "Water"}],
        }
    )
    (entry,) = ask_questions([question])
    ticked = {"kind": "options", "spec_ids": ["o1", "o3"]}

    assert entry["multi_select"] is True
    assert [c["spec_id"] for c in entry["candidates"]] == ["o1", "o2", "o3"]
    assert answer_replies([question], {"q1": ticked}) == ["The user chose: Health; Water"]
    assert answer_replies([question], {"q1": {"kind": "text", "text": "all"}}) == [
        "The user answered in their own words: all"
    ]
    assert answer_replies([question], {"q1": {"kind": "skipped"}}) == [
        "The user left this to you. Go on with Health."
    ]
    assert (
        "multi_select"
        not in ask_questions([question.model_copy(update={"multi_select": False})])[0]
    )
    offered = {"q1": frozenset({"o1", "o3"})}
    assert _picks({"answers": {"q1": ticked}}, offered) == ()
    assert _picks({"answers": {"q1": {"kind": "option", "spec_id": "o1"}}}, offered) == ("o1",)
