"""The orchestrator's turns over the Studio routes: a plain answer, a search,
fetch and chart that lands a card, and the request's budget switching to the
fallback model and closing a call."""

from __future__ import annotations

import logging
from typing import Any

from common.service.logging import JSON_FIELDS
from google.genai import types
from harness.agents.models.surface import STUDIO_FALLBACK_MODEL, STUDIO_MODEL
from harness.settings import Settings
from harness.studio.translate.details import MODEL_SWITCH_NOTE
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted_genai import Reply, call_part
from testkit.harness.scripted_tools import (
    CannedSearch,
    chart,
    definite_envelope,
    fetch_call,
    make_charts_call,
    search_call,
)
from testkit.harness.studio_routes import (
    frame_for,
    orchestrator_app,
    stream,
    studio_client,
    turn_body,
)

from ...support.graph.graph_turns import agent_read


async def test_a_plain_text_turn_streams_the_agents_answer_over_the_studio_routes(
    pg_engine: AsyncEngine,
) -> None:
    app, model = orchestrator_app(
        types.Part.from_text(text="Kenya's GDP was $101 billion."), engine=pg_engine
    )

    async with studio_client(app) as client:
        frames = await stream(client, "/api/studio/turn", turn_body("Kenya's GDP in 2020?"))

    assert [f["event"] for f in frames][-4:] == [
        "message.delta",
        "message.complete",
        "suggestions",
        "done",
    ]
    assert frames[-3]["text"] == "Kenya's GDP was $101 billion."
    assert len(model.requests) == 1
    assert "Kenya's GDP in 2020?" in agent_read(model.requests[0])


async def test_a_search_fetch_and_chart_turn_lands_a_card_over_the_studio_routes(
    pg_engine: AsyncEngine,
) -> None:
    search = CannedSearch(definite_envelope())
    app, model = orchestrator_app(
        Reply(chunks=[[call_part("recall", {"part": "canvas"}), search_call("life expectancy")]]),
        fetch_call(),
        make_charts_call(chart(frame_for())),
        types.Part.from_text(text="Life expectancy in Kenya rose to 62 years."),
        resolver=search,
        engine=pg_engine,
    )

    async with studio_client(app) as client:
        frames = await stream(client, "/api/studio/turn", turn_body("Life expectancy in Kenya?"))

    (call,) = search.calls
    assert call["parts"] == [{"variable": "life expectancy"}]
    assert call["context"] is not None
    tools = [f.get("tool") for f in frames if f["event"] == "activity.step"]
    assert {"search", "fetch", "make_charts", "write_component"} <= set(tools)
    # Both calls of the first response show before either closes, which the page reads
    # as the turn's opening, matching on `search` (docs/studio-contract-v1.md).
    opening = [(f["tool"], f["status"]) for f in frames if f.get("tool")][:4]
    assert opening[:2] == [("recall", "running"), ("search", "running")]
    assert {tool for tool, status in opening[2:] if status != "running"} == {"recall", "search"}
    created = [f for f in frames if f["event"] == "component.created"]
    assert [f["component_id"] for f in created] == ["cmp_scripted0002"]
    assert frames[-1]["event"] == "done"
    complete = next(f for f in frames if f["event"] == "message.complete")
    assert complete["text"] == "Life expectancy in Kenya rose to 62 years."
    drawn = model.requests[-1].contents[-1].parts[0].function_response
    assert drawn.name == "make_charts"
    (card,) = drawn.response["charts"]
    assert card["holds"]["series"] == ["Kenya"]
    assert card["reply_figures"] == [
        {"series": "Kenya", "value": 63.6, "unit": "Year", "period": "2023"}
    ]


# A reply that sends nothing for longer than any test's budget allows.
_STALLED = Reply(chunks=[[types.Part.from_text(text="too late")]], stall_s=30.0)


def _turn_lines(caplog: Any) -> list[dict[str, Any]]:
    """The JSON fields of every `studio.turn` line logged."""
    return [
        fields
        for record in caplog.records
        if isinstance(fields := getattr(record, JSON_FIELDS, None), dict)
        and fields.get("event") == "studio.turn"
    ]


async def test_a_call_with_no_first_chunk_switches_the_turn_to_the_fallback_model(
    pg_engine: AsyncEngine, caplog: Any
) -> None:
    """The first call misses its first-chunk deadline. The status line says
    Studio is switching, the call is sent again to the fallback model, which
    answers, and the turn's line names the fallback."""
    app, model = orchestrator_app(
        _STALLED,
        types.Part.from_text(text="Kenya's GDP was $101 billion."),
        engine=pg_engine,
        settings=Settings(model_first_chunk_s=0.05),
        model_name=STUDIO_MODEL,
    )

    with caplog.at_level(logging.INFO, logger="harness.turn.conversation.store"):
        async with studio_client(app) as client:
            frames = await stream(client, "/api/studio/turn", turn_body("Kenya's GDP in 2020?"))

    assert [r.model for r in model.requests] == [STUDIO_MODEL, STUDIO_FALLBACK_MODEL]
    notes = [
        f for f in frames if f["event"] == "activity.step" and f.get("detail") == MODEL_SWITCH_NOTE
    ]
    assert len(notes) == 1
    complete = next(f for f in frames if f["event"] == "message.complete")
    assert complete["text"] == "Kenya's GDP was $101 billion."
    [line] = _turn_lines(caplog)
    assert (line["status"], line["error"], line["stop"], line["fallback"]) == (
        "closed",
        None,
        None,
        STUDIO_FALLBACK_MODEL,
    )


async def test_a_call_cut_on_model_time_closes_the_turn_with_its_stop_and_no_error(
    pg_engine: AsyncEngine, caplog: Any
) -> None:
    """A call the request's model time cuts closes the turn normally, and the
    turn's line names the stop and no error."""
    app, model = orchestrator_app(
        _STALLED,
        engine=pg_engine,
        settings=Settings(turn_model_time_s=0.05),
        model_name=STUDIO_MODEL,
    )

    with caplog.at_level(logging.INFO, logger="harness.turn.conversation.store"):
        async with studio_client(app) as client:
            frames = await stream(client, "/api/studio/turn", turn_body("Kenya's GDP in 2020?"))

    assert [r.model for r in model.requests] == [STUDIO_MODEL]
    assert frames[-1]["event"] == "done"
    [line] = _turn_lines(caplog)
    assert (line["status"], line["error"], line["stop"], line["fallback"]) == (
        "closed",
        None,
        "turn_model_time_spent",
        None,
    )
