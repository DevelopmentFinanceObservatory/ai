"""Each script ends on an ask, a refused `plan` call or text, so no test needs a recorded task."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, cast

import aiohttp
import httpx
import pytest
from google import genai
from google.genai import errors, types
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.models import usage
from harness.agents.models.settings import AgentSettings
from harness.agents.planner.prompt.declaration import NOT_RUN, PLAN_NAME
from harness.agents.planner.run import MINIMAL_AGENT_NAME
from harness.agents.planner.session import ANSWERS, RESPONSE
from harness.agents.planner.submit.chain import scope_choice_decisions
from harness.cards.plan_card.sentence_tables import StopCode
from harness.pipeline.surface.tool_surface import FixtureSurface, ToolCallResult
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.search.answer import entry_block
from harness.plan.state.held_plan import load_plan, save_plan
from harness.plan.state.plan_slots import PIN_SOURCES_SLOT, PinSource
from harness.plan.state.slot import SessionState
from harness.settings import Settings
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.slots.keys import ORCHESTRATOR_BRIEF_KEY
from harness.turn.store import AgentRecord
from sqlalchemy.ext.asyncio import AsyncEngine
from testkit.harness.scripted_genai import (
    Reply,
    Request,
    ScriptedGenai,
    blocked_reply,
    call_part,
    empty_reply,
    live_call_reply,
    malformed_call_reply,
    reply,
    text_part,
    thought_part,
)
from testkit.harness.turn_driver import numbered_call_ids as _numbered_call_ids

from ...support.agents.gemini_model import (
    HangingGenai,
)
from ...support.agents.host_adapter import (
    sector_switched,
)
from ...support.agents.planner_host import (
    PlannerHarness,
    node_ctx,
    planner_answers,
    planner_calls,
    served_planner,
)
from ...support.agents.planner_node import (
    MODEL,
    QUESTION,
    STREAMED,
    UNREAD,
    USAGE,
    Entry,
    ask_part,
    refused_plan,
    run_planner_entry,
    steps,
    texts,
)
from ...support.agents.route5_wholes import described
from ...support.agents.translated_plan import _translated_plan
from ...support.cards.turn_records import (
    switchable_scope,
)

_SPEC = "spec_" + "c" * 32
_SPEC_NEW = "spec_" + "d" * 32


@pytest.fixture
def plan(decision: Any, requirement: Any, derived_requirement: Any) -> Plan:
    return _translated_plan(decision, requirement, derived_requirement)


def _planner_records(entry: Entry) -> list[AgentRecord]:
    return [record for record in entry.records if record.agent == "planner"]


def _model_contents(request: Request) -> list[types.Content]:
    return [content for content in request.content_list if content.role == "model"]


def _one_call_budget() -> TurnBudget:
    return TurnBudget(model_time_s=60.0, model_calls_max=1, wall_s=60.0, first_chunk_s=30.0)


def _refused_with(output: dict[str, Any] | None, code: StopCode) -> bool:
    return output is not None and output["refused"]["code"] == code


@pytest.mark.parametrize("streamed", list(STREAMED))
async def test_a_reply_streamed_in_chunks_is_stored_and_replayed_as_one_response(
    streamed: str,
) -> None:
    entry = await run_planner_entry([STREAMED[streamed], *texts()])

    (response,) = [record for record in _planner_records(entry) if planner_calls([record])]
    assert response.kind == RESPONSE
    assert [call["name"] for call in planner_calls([response])] == [PLAN_NAME]
    (replayed,) = _model_contents(entry.requests[1])
    assert [part.function_call.name for part in replayed.parts or [] if part.function_call] == [
        PLAN_NAME
    ]


async def test_a_live_shaped_call_reply_is_replayed_without_an_empty_text_part() -> None:
    """Replies are streamed as live Gemini streams a function call."""
    entry = await run_planner_entry([live_call_reply(refused_plan("p1"), usage=USAGE), *texts()])

    (replayed,) = _model_contents(entry.requests[1])
    assert replayed.parts is not None
    assert replayed.parts[-1] != types.Part(text="")
    stored = [part for record in _planner_records(entry) for part in record.body["parts"]]
    assert {"text": ""} not in stored


async def test_an_ask_pauses_the_run_and_its_answer_resumes_the_entry() -> None:
    entry = await run_planner_entry(
        [reply(ask_part("a1"), usage=USAGE), *texts()],
        [{}, {"answer": {"answers": {"q1": {"kind": "text", "text": "2020"}}}}],
    )

    assert entry.outputs[0] is None, "the ask pauses the first run"
    assert entry.outputs[1] is not None
    brief = "".join(
        part.text or ""
        for content in entry.requests[1].content_list
        for part in content.parts or []
    )
    assert 'You asked: "Which source did you mean?"\nThe user answered: 2020' in brief
    kinds = [step["kind"] for step in steps(entry.records) if step["kind"] in ("call", "answer")]
    assert kinds == ["call", "answer"]


@pytest.mark.parametrize(
    "sibling",
    [call_part(PLAN_NAME, UNREAD, id="p1"), call_part("ask_user", {"questions": []}, id="a2")],
    ids=["plan", "ask"],
)
async def test_an_ask_beside_a_call_stores_one_answers_event(sibling: types.Part) -> None:
    entry = await run_planner_entry([reply(ask_part("a1"), sibling, usage=USAGE)])

    assert sibling.function_call is not None
    (answers,) = [record for record in _planner_records(entry) if record.kind == ANSWERS]
    first, second = planner_answers([answers])
    assert [first["id"], second["id"]] == ["a1", sibling.function_call.id]
    assert first["response"]["status"] == "asked"
    assert second["response"] == {"outcome": NOT_RUN}


async def test_a_call_a_bound_closes_logs_the_usage_its_chunks_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Operators cost a turn from its `token usage` lines."""
    unfinished = Reply(chunks=[[text_part("Partly")]], usage=USAGE, finish_reason=None)
    scripted = HangingGenai([unfinished], hang_after=1)
    adapter = served_planner(scripted)
    budget = TurnBudget(model_time_s=0.05, model_calls_max=30, wall_s=60.0, first_chunk_s=30.0)
    token = current_turn_budget.set(budget)
    try:
        with caplog.at_level(logging.INFO, logger=usage.logger.name):
            output = await PlannerHarness().run(adapter, question=QUESTION, readings=[])
    finally:
        current_turn_budget.reset(token)

    assert _refused_with(output, StopCode.TURN_MODEL_TIME_SPENT)
    assert [record.args for record in caplog.records if record.name == usage.logger.name] == [
        (MINIMAL_AGENT_NAME, 120, 40, 9, 4, 133)
    ]


@pytest.mark.parametrize(
    "response",
    [
        reply(text_part("Cut off"), usage=USAGE, finish_reason=types.FinishReason.MAX_TOKENS),
        blocked_reply(),
        empty_reply(),
    ],
    ids=["max-tokens", "blocked", "empty"],
)
async def test_a_response_that_errs_or_holds_nothing_ends_the_run_with_no_plan(
    response: Reply,
) -> None:
    entry = await run_planner_entry([response, response])

    assert _refused_with(entry.outputs[0], StopCode.PLAN_NOT_READY)
    assert len(entry.requests) == 2


async def test_a_function_call_gemini_could_not_parse_is_sent_once_more(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each attempt counts as a model call of the turn's budget, and no record stores the discarded
    response.
    """
    budget = TurnBudget(model_time_s=60.0, model_calls_max=30, wall_s=60.0, first_chunk_s=30.0)
    with caplog.at_level(logging.INFO, logger=usage.logger.name):
        entry = await run_planner_entry(
            [malformed_call_reply(usage=USAGE), reply(ask_part("a1"), usage=USAGE)],
            budget=lambda: budget,
        )

    assert entry.outputs == [None]
    first, second = entry.requests
    assert first.contents == second.contents
    stored = [part for record in _planner_records(entry) for part in record.body["parts"]]
    assert not [
        part for part in stored if "thought_signature" in part and "function_call" not in part
    ]
    assert [record.args for record in caplog.records if record.name == usage.logger.name] == [
        (MINIMAL_AGENT_NAME, 120, 40, 9, 4, 133)
    ] * 2
    assert budget.model_calls == 2


async def test_a_function_call_gemini_could_not_parse_twice_ends_the_run_with_no_plan() -> None:
    """The planner sends a response with no call once more, so there are four requests in all."""
    entry = await run_planner_entry([malformed_call_reply(usage=USAGE)] * 4)

    assert _refused_with(entry.outputs[0], StopCode.PLAN_NOT_READY)
    assert len(entry.requests) == 4


async def test_a_resent_call_counts_against_the_turns_call_cap() -> None:
    entry = await run_planner_entry([malformed_call_reply(usage=USAGE)], budget=_one_call_budget)

    assert _refused_with(entry.outputs[0], StopCode.TURN_MODEL_CALLS_SPENT)
    assert len(entry.requests) == 1


async def test_two_entries_at_once_on_one_adapter_keep_to_their_own_runs() -> None:
    scripted = ScriptedGenai([reply(ask_part("a1")), reply(ask_part("a1"))])
    adapter = served_planner(scripted)
    questions = ("kenya debt", "ghana aid")
    harnesses = [PlannerHarness({ORCHESTRATOR_BRIEF_KEY: question}) for question in questions]

    outputs = await asyncio.gather(
        *(
            harness.run(adapter, question=question, readings=[])
            for harness, question in zip(harnesses, questions, strict=True)
        )
    )

    assert outputs == [None, None]
    asked = sorted(
        "".join(part.text or "" for part in request.content_list[0].parts or [])
        for request in scripted.requests
    )
    assert [
        text.startswith(f"Question: {question}\n")
        for question, text in zip(sorted(questions), asked, strict=True)
    ] == [True, True]
    first, second = [
        [record for record in await harness.records() if record.agent == "planner"]
        for harness in harnesses
    ]
    assert first == second


class _Hanging:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(
        self, *, op: Any, arguments: Mapping[str, object], on_progress: Any = None
    ) -> ToolCallResult:
        del op, arguments, on_progress
        self.started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


async def test_a_stop_while_a_planner_tool_hangs_stores_neither_call_nor_any_record_of_the_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The cancellation is no tool failure."""
    surface = _Hanging()
    scripted = ScriptedGenai(
        [reply(refused_plan("p1")), reply(call_part("get_skill", {"skill_id": "faq"}, id="s1"))]
    )
    adapter = served_planner(scripted, surface=cast(Any, surface))
    harness = PlannerHarness()
    with caplog.at_level(logging.ERROR):
        running = asyncio.create_task(harness.run(adapter, question=QUESTION, readings=[]))
        await asyncio.wait_for(surface.started.wait(), timeout=5)
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running

    assert len(scripted.requests) == 2
    assert [record for record in await harness.records() if record.agent == "planner"] == []
    assert dict(await harness.state()) == {}
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


def _pinned_plan(plan: Plan) -> tuple[Plan, DatasetRequirement, dict[str, PinSource]]:
    scope = switchable_scope()
    switched = sector_switched(scope)
    blocks = {
        spec_id: entry_block(part)
        for spec_id, choices in ((_SPEC, scope), (_SPEC_NEW, switched))
        for part in [described({"spec_id": spec_id, "resolved": {"scope_choices": choices}})]
    }
    shown = {spec_id: PinSource(block=block, settled=True) for spec_id, block in blocks.items()}
    scoped = scope_choice_decisions({_SPEC: shown[_SPEC]})[_SPEC]
    dataset = next(r for r in plan.evidence_requirements if isinstance(r, DatasetRequirement))
    pinned = dataset.model_copy(
        update={
            "source_spec_id": _SPEC,
            "decision_ids": (*dataset.decision_ids, *(d.slot for d in scoped)),
        }
    )
    pinned_plan = Plan.model_validate(
        {
            **plan.model_dump(),
            "decisions": [*plan.decisions, *scoped],
            "evidence_requirements": [
                pinned if r.id == dataset.id else r for r in plan.evidence_requirements
            ],
        }
    )
    return pinned_plan, pinned.model_copy(update={"source_spec_id": _SPEC_NEW}), shown


async def test_a_revision_after_an_entry_reads_the_steps_of_its_stored_ask_and_answer(
    plan: Plan,
) -> None:
    pinned, repinned, shown = _pinned_plan(plan)

    async def translate(call: Any) -> dict[str, object]:
        draft = load_plan(cast(SessionState, call.state))
        assert draft is not None
        assert plan.translation is not None and plan.workflow is not None
        save_plan(
            cast(SessionState, call.state),
            draft.with_translation(translation=plan.translation, workflow=plan.workflow),
        )
        return {"outcome": "ok"}

    async def revise(adapter: PlannerAdapter, harness: PlannerHarness) -> dict[str, Any]:
        ctx = node_ctx(state=await harness.state(), records=await harness.records())
        PIN_SOURCES_SLOT.write(cast(SessionState, ctx.state), shown)
        return await adapter.revise(
            ctx=ctx,
            prior_plan=pinned.model_dump(mode="json"),
            evidence_requirements=[repinned.model_dump(mode="json")],
            inherits={_SPEC_NEW: _SPEC},
        )

    ask = call_part(
        "ask_user",
        {
            "questions": [
                {
                    "question": "Which source did you mean?",
                    "options": [{"spec_id": _SPEC, "label": "external debt"}],
                }
            ]
        },
        id="a1",
    )
    prior = {"prior_plan": pinned.model_dump(mode="json")}
    entry = await run_planner_entry(
        [reply(ask, usage=USAGE), *texts()],
        [
            prior,
            {**prior, "answer": {"answers": {"q1": {"kind": "option", "spec_id": _SPEC}}}},
        ],
        translate=translate,
        then=revise,
    )

    revised = entry.outputs[-1]
    assert revised is not None and "plan" in revised, revised
    revision = Plan.model_validate(revised["plan"])
    assert revision.status is PlanStatus.PENDING_APPROVAL
    sector = next(d for d in revision.decisions if d.slot == f"scope_sector_{_SPEC_NEW}")
    assert sector.resolved_by is not None and sector.resolved_by.value == "user"


def _error_frame(frames: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    (error,) = [frame["error"] for frame in frames if frame["event"] == "error"]
    return error["error"], error["retry"]


async def _studio_frames(planner: PlannerAdapter, engine: AsyncEngine) -> list[Any]:
    # Studio's wiring is imported here alone, so the entry tests above load apart from it.
    from testkit.harness.scripted_tools import plan_call as orchestrator_plan  # noqa: PLC0415
    from testkit.harness.studio_routes import stream, studio_client, turn_body  # noqa: PLC0415

    from ...support.studio.studio_app import build_app, plain_text_part  # noqa: PLC0415

    app = build_app(
        orchestrator_plan(QUESTION), plain_text_part("Planned."), planner=planner, engine=engine
    )
    async with studio_client(app) as client:
        with _numbered_call_ids():
            return await stream(client, "/api/studio/turn", turn_body(QUESTION))


@pytest.mark.parametrize(
    "failed",
    [
        pytest.param(
            Reply(open_error=errors.ServerError(503, {"error": {"code": 503}})),
            id="unavailable-at-open",
        ),
        pytest.param(
            Reply(
                chunks=[[thought_part("Weighing.")], [call_part(PLAN_NAME, UNREAD, id="p1")]],
                cut_after=1,
                cut_with=aiohttp.ClientPayloadError("Response payload is not completed"),
            ),
            id="payload-cut-mid-stream",
        ),
    ],
)
async def test_a_dropped_gemini_call_ends_the_studio_turn_as_retry_later(
    failed: Reply, pg_engine: AsyncEngine
) -> None:
    frames = await _studio_frames(served_planner(ScriptedGenai([failed])), pg_engine)

    assert _error_frame(frames) == ("transient_unavailable", "retry_after_delay")


def _sse_chunk(
    *parts: dict[str, Any],
    response_id: str,
    token: bytes | None = None,
    finish: str | None = None,
) -> bytes:
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": list(parts)}}
    if token is not None:
        candidate["continuationToken"] = base64.b64encode(token).decode()
    if finish is not None:
        candidate["finishReason"] = finish
    body = {
        "candidates": [candidate],
        "responseId": response_id,
        "modelVersion": MODEL,
    }
    return f"data: {json.dumps(body)}\r\n\r\n".encode()


class _Dropping(httpx.AsyncByteStream):
    def __init__(self, events: Sequence[bytes], *, dropped: bool) -> None:
        self._events = events
        self._dropped = dropped

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self._events:
            yield event
        if self._dropped:
            raise httpx.RemoteProtocolError("peer closed connection without sending complete body")


async def test_a_stream_google_genai_resumed_over_a_repeated_call_ends_the_turn_as_retry_later(
    pg_engine: AsyncEngine,
) -> None:
    """The SDK resumes from the last continuation token, which does not cover the function call, so
    the resumed request repeats it.
    """
    token = b"checkpoint-1"
    call = {"functionCall": {"name": PLAN_NAME, "args": UNREAD}, "thoughtSignature": "c2ln"}
    hops = [
        _Dropping(
            [
                _sse_chunk({"text": "Weighing.", "thought": True}, response_id="r1", token=token),
                _sse_chunk(call, response_id="r1"),
            ],
            dropped=True,
        ),
        _Dropping([_sse_chunk(call, response_id="r2", finish="STOP")], dropped=False),
    ]
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=hops[len(sent) - 1]
        )

    client = genai.Client(
        api_key="scripted",
        http_options=types.HttpOptions(
            async_client_args={"transport": httpx.MockTransport(handler)}
        ),
    )
    adapter = PlannerAdapter(
        settings=Settings(),
        agent_settings=AgentSettings(),
        surface=FixtureSurface(schemas=[]),
        client=client,
    )

    frames = await _studio_frames(adapter, pg_engine)

    assert len(sent) == 2
    assert base64.b64encode(token) in sent[1], "the SDK resumed from the thought's checkpoint"
    assert _error_frame(frames) == ("transient_unavailable", "retry_after_delay")
