"""The served planner's entry, run as the turn's `planner` node runs it.

Each entry runs on one script of a scripted google-genai client through
`tests.planner_host.PlannerHarness`, in a turn of its own. The tests check what
the adapter answers, the requests the model received, the records the turn's
transcript holds and the state it keeps. The scripts end a run on an ask, a
refused `plan` call or text, which need no recorded task.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import aiohttp
import httpx
import pytest
from google import genai
from google.genai import errors, types
from harness.agents.host.adapter import PlannerAdapter
from harness.agents.models import usage
from harness.agents.planner.prompt.declaration import NOT_RUN, PLAN_NAME
from harness.agents.planner.run import MINIMAL_AGENT_NAME
from harness.agents.planner.session import ANSWERS, RESPONSE, session_steps
from harness.agents.planner.submit.chain import scope_choice_decisions
from harness.agents.planner.translate.tool import Translate
from harness.cards.plan_card.sentence_tables import StopCode
from harness.pipeline.surface.tool_surface import FixtureSurface, ToolCallResult, ToolSurface
from harness.plan.model.decisions import PlanStatus
from harness.plan.model.plan import Plan, load_plan, save_plan
from harness.plan.model.requirements import DatasetRequirement
from harness.plan.state.plan_slots import PinSource, SessionState, save_pin_sources
from harness.settings import Settings
from harness.turn.budget import TurnBudget, current_turn_budget
from harness.turn.slots.keys import ORCHESTRATOR_BRIEF_KEY
from harness.turn.store import AgentRecord
from sqlalchemy.ext.asyncio import AsyncEngine

from .agents.host.test_adapter import _sector_switched
from .agents.models.test_gemini_model import _HangingGenai
from .cards.records.test_turn_records import _switchable_scope
from .planner_host import (
    PlannerHarness,
    ask_call,
    node_ctx,
    planner_answers,
    planner_calls,
    served_planner,
)
from .scripted_genai import (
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
    usage_metadata,
)
from .support.translated_plan import _translated_plan
from .turn_driver import numbered_call_ids as _numbered_call_ids

# The planner model the tests name.
_MODEL = "gemini-3.8-flash"
# Gemini signs the first function call of a response it thought before.
_SIGNED = b"scripted-signature"
_USAGE = usage_metadata(prompt=120, cached=40, candidates=9, thoughts=4)
_QUESTION = "kenya debt"
_SPEC = "spec_" + "c" * 32
_SPEC_NEW = "spec_" + "d" * 32
# A program the server refuses: it reads a spec no reading holds.
_UNREAD = {"steps": [{"id": "x", "op": "read", "spec": "spec_" + "0" * 32}]}
_TEXT = "No plan."


@pytest.fixture
def plan(decision: Any, requirement: Any, derived_requirement: Any) -> Plan:
    return _translated_plan(decision, requirement, derived_requirement)


# --- The planner's runs ---------------------------------------------------------------------


def _refused_plan(id: str, *, signature: bytes | None = _SIGNED) -> types.Part:
    """A `plan` call the server refuses."""
    return call_part(PLAN_NAME, _UNREAD, id=id, signature=signature)


def _ask(id: str) -> types.Part:
    """The planner's `ask_user` call putting one question to the user."""
    return ask_call("Which source did you mean?", id=id)


def _texts(count: int = 2) -> list[Reply]:
    """The replies of a model that answers in text alone, which the planner sends
    again once before it ends the run."""
    return [reply(text_part(_TEXT), usage=_USAGE) for _ in range(count)]


@dataclass
class _Entry:
    """What an entry's runs answered, sent and left: the turn's transcript and state."""

    outputs: list[dict[str, Any] | None]
    requests: list[Request]
    records: list[AgentRecord]
    state: dict[str, Any]
    # The events the entry's runs emitted.
    emitted: list[Any]


async def _entry(
    replies: Sequence[Reply],
    runs: Sequence[Mapping[str, Any]] = ({},),
    *,
    budget: Callable[[], TurnBudget] | None = None,
    translate: Translate | None = None,
    surface: ToolSurface | None = None,
    then: Callable[[PlannerAdapter, PlannerHarness], Any] | None = None,
) -> _Entry:
    """Run `runs` in one turn on one adapter of the served planner, the call ids the
    planner's model draws numbered (`_numbered_call_ids`)."""
    scripted = ScriptedGenai(replies)
    adapter = served_planner(scripted, translate=translate, surface=surface)
    harness = PlannerHarness()
    outputs: list[dict[str, Any] | None] = []
    with _numbered_call_ids():
        for arguments in runs:
            kwargs = {"question": _QUESTION, "readings": [], **arguments}
            token = current_turn_budget.set(budget() if budget is not None else None)
            try:
                outputs.append(await harness.run(adapter, **kwargs))
            finally:
                current_turn_budget.reset(token)
        if then is not None:
            outputs.append(await then(adapter, harness))
    return _Entry(
        outputs=outputs,
        requests=scripted.requests,
        records=await harness.records(),
        state=dict(await harness.state()),
        emitted=harness.emitted,
    )


def _steps(records: Sequence[AgentRecord]) -> list[dict[str, Any]]:
    """The steps `session_steps` reads from `records`, each by its fields."""
    return [step._asdict() for step in session_steps(records)]


def _planner_records(entry: _Entry) -> list[AgentRecord]:
    return [record for record in entry.records if record.agent == "planner"]


def _model_contents(request: Request) -> list[types.Content]:
    """The model's own turns a request replays."""
    return [content for content in request.content_list if content.role == "model"]


def _one_call_budget() -> TurnBudget:
    """A budget whose call cap closes every call after the first."""
    return TurnBudget(model_time_s=60.0, model_calls_max=1, wall_s=60.0, first_chunk_s=30.0)


def _refused_with(output: dict[str, Any] | None, code: StopCode) -> bool:
    return output is not None and output["refused"]["code"] == code


# --- Responses --------------------------------------------------------------------------------


# Replies streamed over several chunks, as Gemini streams every call.
_STREAMED = {
    "thought-then-signed-call": Reply(
        chunks=[
            [thought_part("Weighing the debt sources.", signature=None)],
            [call_part(PLAN_NAME, _UNREAD, id="p1", signature=_SIGNED)],
            [],
        ],
        usage=_USAGE,
    ),
    "text-over-three-chunks": Reply(
        chunks=[
            [text_part("I will ")],
            [text_part("plan ")],
            [text_part("the debt.")],
            [call_part(PLAN_NAME, _UNREAD, id="p1", signature=_SIGNED)],
        ],
        usage=_USAGE,
    ),
    "thoughts-text-and-call": Reply(
        chunks=[
            [thought_part("Weighing the sources", signature=_SIGNED)],
            [thought_part(" and the years.", signature=None)],
            [text_part("Planning ")],
            [text_part("now.")],
            [call_part(PLAN_NAME, _UNREAD, id="p1")],
            [],
        ],
        usage=_USAGE,
    ),
}


@pytest.mark.parametrize("streamed", list(_STREAMED))
async def test_a_reply_streamed_in_chunks_is_stored_and_replayed_as_one_response(
    streamed: str,
) -> None:
    """A reply split over several chunks is stored as one response record holding
    its call once, and the request after it replays that reply as one model turn."""
    entry = await _entry([_STREAMED[streamed], *_texts()])

    (response,) = [record for record in _planner_records(entry) if planner_calls([record])]
    assert response.kind == RESPONSE
    assert [call["name"] for call in planner_calls([response])] == [PLAN_NAME]
    (replayed,) = _model_contents(entry.requests[1])
    assert [part.function_call.name for part in replayed.parts or [] if part.function_call] == [
        PLAN_NAME
    ]


async def test_a_live_shaped_call_reply_is_replayed_without_an_empty_text_part() -> None:
    """Replies streamed as live Gemini streams a function call (`live_call_reply`):
    the refused plan's model turn is replayed and stored with no empty text part
    after the call."""
    entry = await _entry([live_call_reply(_refused_plan("p1"), usage=_USAGE), *_texts()])

    (replayed,) = _model_contents(entry.requests[1])
    assert replayed.parts is not None
    assert replayed.parts[-1] != types.Part(text="")
    stored = [part for record in _planner_records(entry) for part in record.body["parts"]]
    assert {"text": ""} not in stored


async def test_an_ask_pauses_the_run_and_its_answer_resumes_the_entry() -> None:
    """The ask pauses the first run, and the next run carries the question and the
    user's answer in its brief. The turn's steps hold the ask and its answer."""
    entry = await _entry(
        [reply(_ask("a1"), usage=_USAGE), *_texts()],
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
    kinds = [step["kind"] for step in _steps(entry.records) if step["kind"] in ("call", "answer")]
    assert kinds == ["call", "answer"]


@pytest.mark.parametrize(
    "sibling",
    [call_part(PLAN_NAME, _UNREAD, id="p1"), call_part("ask_user", {"questions": []}, id="a2")],
    ids=["plan", "ask"],
)
async def test_an_ask_beside_a_call_stores_one_answers_event(sibling: types.Part) -> None:
    """The ask ends the run, so a call beside it is not run. The answers of the
    response's calls are stored as one record, in call order."""
    entry = await _entry([reply(_ask("a1"), sibling, usage=_USAGE)])

    assert sibling.function_call is not None
    (answers,) = [record for record in _planner_records(entry) if record.kind == ANSWERS]
    first, second = planner_answers([answers])
    assert [first["id"], second["id"]] == ["a1", sibling.function_call.id]
    assert first["response"]["status"] == "asked"
    assert second["response"] == {"outcome": NOT_RUN}


# --- The turn's budget ------------------------------------------------------------------------


async def test_a_call_a_bound_closes_logs_the_usage_its_chunks_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The stream stops after a chunk that reported usage, and the model-time
    bound closes the call. Operators cost a turn from its `token usage` lines,
    so the closed call logs the usage it reported."""
    unfinished = Reply(chunks=[[text_part("Partly")]], usage=_USAGE, finish_reason=None)
    scripted = _HangingGenai([unfinished], hang_after=1)
    adapter = served_planner(scripted)
    budget = TurnBudget(model_time_s=0.05, model_calls_max=30, wall_s=60.0, first_chunk_s=30.0)
    token = current_turn_budget.set(budget)
    try:
        with caplog.at_level(logging.INFO, logger=usage.logger.name):
            output = await PlannerHarness().run(adapter, question=_QUESTION, readings=[])
    finally:
        current_turn_budget.reset(token)

    assert _refused_with(output, StopCode.TURN_MODEL_TIME_SPENT)
    assert [record.args for record in caplog.records if record.name == usage.logger.name] == [
        (MINIMAL_AGENT_NAME, 120, 40, 9, 4, 133)
    ]


# --- Responses that are no turn ---------------------------------------------------------------


@pytest.mark.parametrize(
    "response",
    [
        reply(text_part("Cut off"), usage=_USAGE, finish_reason=types.FinishReason.MAX_TOKENS),
        blocked_reply(),
        empty_reply(),
    ],
    ids=["max-tokens", "blocked", "empty"],
)
async def test_a_response_that_errs_or_holds_nothing_ends_the_run_with_no_plan(
    response: Reply,
) -> None:
    """A response cut at its token limit, a blocked prompt and an empty response each
    end the run, after the one request that follows, with no plan."""
    entry = await _entry([response, response])

    assert _refused_with(entry.outputs[0], StopCode.PLAN_NOT_READY)
    assert len(entry.requests) == 2


async def test_a_function_call_gemini_could_not_parse_is_sent_once_more(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A reply streamed as live Gemini streams a function call it could not
    parse (`malformed_call_reply`) is discarded and the same request sent again.
    The ask the second reply makes pauses the run, no record stores the discarded
    response, and each attempt logs its own usage line and counts as a model call
    of the turn's budget."""
    budget = TurnBudget(model_time_s=60.0, model_calls_max=30, wall_s=60.0, first_chunk_s=30.0)
    with caplog.at_level(logging.INFO, logger=usage.logger.name):
        entry = await _entry(
            [malformed_call_reply(usage=_USAGE), reply(_ask("a1"), usage=_USAGE)],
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
    """A reply Gemini could not parse is sent again once; the second such reply is
    a response with no call, which the planner sends again once more. The run ends
    on `StopCode.PLAN_NOT_READY` after those four requests and no more."""
    entry = await _entry([malformed_call_reply(usage=_USAGE)] * 4)

    assert _refused_with(entry.outputs[0], StopCode.PLAN_NOT_READY)
    assert len(entry.requests) == 4


async def test_a_resent_call_counts_against_the_turns_call_cap() -> None:
    """The turn's cap is one model call, so the resend of a call Gemini could not
    parse is closed by the cap and ends the run on its code."""
    entry = await _entry([malformed_call_reply(usage=_USAGE)], budget=_one_call_budget)

    assert _refused_with(entry.outputs[0], StopCode.TURN_MODEL_CALLS_SPENT)
    assert len(entry.requests) == 1


# --- Entries at once, and a Stop ----------------------------------------------------------------


async def test_two_entries_at_once_on_one_adapter_keep_to_their_own_runs() -> None:
    """One adapter serves two entries running at once, each in its own turn. Each
    request carries its own entry's question, and each turn's transcript holds the
    same planner records as the other's."""
    scripted = ScriptedGenai([reply(_ask("a1")), reply(_ask("a1"))])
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
    """A tool surface whose call waits for ever, after it has begun."""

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
    """The Stop's cancellation reaches the hanging tool as a cancellation. The
    run logs no tool failure and records no refusal. The Stop closes the turn
    as the last boundary stored it, so no record of the run is stored."""
    surface = _Hanging()
    scripted = ScriptedGenai(
        [reply(_refused_plan("p1")), reply(call_part("get_skill", {"skill_id": "faq"}, id="s1"))]
    )
    adapter = served_planner(scripted, surface=cast(Any, surface))
    harness = PlannerHarness()
    with caplog.at_level(logging.ERROR):
        running = asyncio.create_task(harness.run(adapter, question=_QUESTION, readings=[]))
        await asyncio.wait_for(surface.started.wait(), timeout=5)
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running

    assert len(scripted.requests) == 2
    assert [record for record in await harness.records() if record.agent == "planner"] == []
    assert dict(await harness.state()) == {}
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


# --- A revision after the entry ----------------------------------------------------------------


def _pinned_plan(plan: Plan) -> tuple[Plan, DatasetRequirement, dict[str, PinSource]]:
    """`plan` with its dataset pinned to `_SPEC`, whose scope offers a sector
    switch, the requirement re-pinned to `_SPEC_NEW` with the sector switched,
    and the pin sources of both."""
    scope = _switchable_scope()
    switched = _sector_switched(scope)
    blocks = {
        _SPEC: {"spec_id": _SPEC, "resolved": {"scope_choices": scope}},
        _SPEC_NEW: {"spec_id": _SPEC_NEW, "resolved": {"scope_choices": switched}},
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
    """The user picked `_SPEC` answering the planner's ask. A sector switch then
    re-pins it to `_SPEC_NEW` with no model call, and the decision the switch
    makes is the user's, read from the entry's stored ask and answer."""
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
        # The switch runs later in the same turn, over its state and transcript.
        ctx = node_ctx(state=await harness.state(), records=await harness.records())
        save_pin_sources(cast(SessionState, ctx.state), shown)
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
    entry = await _entry(
        [reply(ask, usage=_USAGE), *_texts()],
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


# --- A Gemini transport failure reaching Studio -------------------------------------------------


def _error_frame(frames: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    """The machine-readable code and retry mode of the turn's stream-fatal frame."""
    (error,) = [frame["error"] for frame in frames if frame["event"] == "error"]
    return error["error"], error["retry"]


async def _studio_frames(planner: PlannerAdapter, engine: AsyncEngine) -> list[Any]:
    """The frames of a Studio turn whose orchestrator hands the question to `planner`."""
    # Studio's wiring is imported by the Studio tests alone, so the entry
    # tests above load apart from it.
    from .scripted_tools import plan_call as orchestrator_plan  # noqa: PLC0415
    from .studio.test_routes import _app, _text  # noqa: PLC0415
    from .studio_routes import stream, studio_client, turn_body  # noqa: PLC0415

    app = _app(orchestrator_plan(_QUESTION), _text("Planned."), planner=planner, engine=engine)
    async with studio_client(app) as client:
        with _numbered_call_ids():
            return await stream(client, "/api/studio/turn", turn_body(_QUESTION))


@pytest.mark.parametrize(
    "failed",
    [
        pytest.param(
            Reply(open_error=errors.ServerError(503, {"error": {"code": 503}})),
            id="unavailable-at-open",
        ),
        pytest.param(
            Reply(
                chunks=[[thought_part("Weighing.")], [call_part(PLAN_NAME, _UNREAD, id="p1")]],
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
    """One `streamGenerateContent?alt=sse` event as the Gemini API sends it."""
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": list(parts)}}
    if token is not None:
        candidate["continuationToken"] = base64.b64encode(token).decode()
    if finish is not None:
        candidate["finishReason"] = finish
    body = {
        "candidates": [candidate],
        "responseId": response_id,
        "modelVersion": _MODEL,
    }
    return f"data: {json.dumps(body)}\r\n\r\n".encode()


class _Dropping(httpx.AsyncByteStream):
    """A response body that sends `events`, then drops the connection when
    `dropped` is set."""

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
    """The real google-genai client streams a checkpointed thought, then a
    function call no continuation token covers, then the connection drops. The
    SDK resumes from the thought's token and the resumed request repeats the
    call. The planner refuses the repeat, so the tool runs no time at all, and
    the turn ends as the dropped connection it is: retry later."""
    token = b"checkpoint-1"
    call = {"functionCall": {"name": PLAN_NAME, "args": _UNREAD}, "thoughtSignature": "c2ln"}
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
    adapter = PlannerAdapter(settings=Settings(), surface=FixtureSurface(schemas=[]), client=client)

    frames = await _studio_frames(adapter, pg_engine)

    assert len(sent) == 2
    assert base64.b64encode(token) in sent[1], "the SDK resumed from the thought's checkpoint"
    assert _error_frame(frames) == ("transient_unavailable", "retry_after_delay")
