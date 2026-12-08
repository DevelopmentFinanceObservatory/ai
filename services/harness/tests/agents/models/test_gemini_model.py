"""Tests for `harness.agents.models.gemini_model`, the agents' Gemini model.

Bounds are fractions of a second, so a cut fires at once.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any, cast

import pytest
from google.genai import Client, _api_client, errors, types
from harness.agents.models.gemini_agent import without_unsigned_thoughts
from harness.agents.models.gemini_model import gemini_model
from harness.agents.models.gemini_wire import (
    CLIENT_CALL_ID_PREFIX,
    UnexpectedRequestFormError,
    in_canonical_form,
    model_retry_options,
)
from harness.cards.plan_card.sentence_tables import StopCode, refusal_sentence
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai._framing import lookalike_frame_note, lookalike_note_announcement
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.instrumented import InstrumentationSettings, InstrumentedModel
from testkit.harness.scripted_genai import (
    Reply,
    ScriptedGenai,
    call_part,
    client_error,
    malformed_call_reply,
    reply,
    text_part,
    thought_part,
    usage_metadata,
)

from ...support.agents.gemini_model import (
    INSTRUCTION,
    MODEL,
    PARAMETERS,
    After,
    HangingGenai,
    VersionedGenai,
    budget_with,
    pai,
)


def _pai_text(response: ModelResponse) -> str:
    return "".join(part.content for part in response.parts if isinstance(part, TextPart))


async def test_a_cut_after_a_function_call_chunk_delivers_only_the_closing_sentence() -> None:
    script = [Reply(chunks=[[call_part("lookup", {"key": "gh"})], [text_part("late")]])]
    pai_scripted = HangingGenai(script, hang_after=1)
    pai_budget = budget_with(model_time_s=0.05)
    after = After()

    response = await pai(
        gemini_model(
            MODEL,
            client=pai_scripted.client,
            budget=pai_budget,
            after_response=after,
            role="planner",
        )
    )

    sentence = refusal_sentence({"code": StopCode.TURN_MODEL_TIME_SPENT})
    assert not any(isinstance(part, ToolCallPart) for part in response.parts)
    assert _pai_text(response) == sentence
    assert pai_budget.closed is not None
    assert pai_budget.closed["code"] == StopCode.TURN_MODEL_TIME_SPENT
    assert after.calls == [(StopCode.TURN_MODEL_TIME_SPENT, None)]


async def test_a_first_chunk_stall_is_resent_once_and_the_second_answer_delivered() -> None:
    script = [
        Reply(chunks=[[text_part("stalled")]], stall_s=5.0),
        reply(text_part("Accra")),
    ]
    pai_scripted = ScriptedGenai(script)

    response = await pai(
        gemini_model(
            MODEL,
            client=pai_scripted.client,
            budget=budget_with(first_chunk_s=0.05),
            role="planner",
        )
    )

    assert len(pai_scripted.requests) == 2
    assert _pai_text(response) == "Accra"


_HYDROGEN = "gemini-4-hydrogen"
_FLASH = "gemini-3.8-flash"


@pytest.mark.parametrize(
    "stream",
    [{"role": "planner"}, {"role": "orchestrator", "passes_text": True}],
)
async def test_a_call_with_no_first_chunk_goes_to_the_fallback_and_the_request_stays_there(
    stream: dict[str, Any], exported_spans: InMemorySpanExporter
) -> None:
    scripted = ScriptedGenai(
        [
            Reply(chunks=[[text_part("stalled")]], stall_s=5.0),
            reply(text_part("Accra")),
            reply(text_part("Kumasi")),
            reply(text_part("Tamale")),
        ]
    )
    request_budget = budget_with(first_chunk_s=0.05, fallback_model=_FLASH)

    def model(budget: Any) -> InstrumentedModel:
        return InstrumentedModel(
            gemini_model(_HYDROGEN, client=scripted.client, budget=budget, **stream),
            InstrumentationSettings(include_content=False),
        )

    responses = [
        await pai(model(request_budget)),
        await pai(model(request_budget)),
        await pai(model(budget_with(first_chunk_s=0.05, fallback_model=_FLASH))),
    ]

    assert [request.model for request in scripted.requests] == [
        _HYDROGEN,
        _FLASH,
        _FLASH,
        _HYDROGEN,
    ]
    assert [_pai_text(response) for response in responses] == ["Accra", "Kumasi", "Tamale"]
    assert [response.model_name for response in responses] == [_FLASH, _FLASH, _HYDROGEN]
    assert request_budget.model_calls == 2
    switched, later, fresh = (span.attributes or {} for span in exported_spans.get_finished_spans())
    for attributes in (switched, later):
        assert attributes["gen_ai.request.model"] == _HYDROGEN
        assert attributes["gen_ai.response.model"] == _FLASH
        assert attributes["dfo.model.fallback"] == _FLASH
        assert attributes["langfuse.observation.model.name"] == _FLASH
    assert cast(float, switched["dfo.model.fallback_waited_s"]) >= 0.05
    assert "dfo.model.fallback_waited_s" not in later
    assert fresh["gen_ai.response.model"] == _HYDROGEN
    assert "dfo.model.fallback" not in fresh


async def test_a_response_is_named_after_the_model_sent_and_replays_its_signature_to_it() -> None:
    """Gemini may report a dated version of the model it was sent. The response
    is named after the model sent, so that model reads its signature back."""
    scripted = VersionedGenai(
        [reply(call_part("lookup", {"key": "gh"}, signature=b"sig")), reply(text_part("Accra"))],
        version=f"{_HYDROGEN}-preview-12-2026",
    )
    model = gemini_model(_HYDROGEN, client=scripted.client, budget=None, role="planner")

    response = await pai(model)
    messages = [
        ModelRequest(parts=[UserPromptPart("Total ODA to Ghana?")], instructions=INSTRUCTION),
        response,
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="lookup", content="ok", tool_call_id=part.tool_call_id)
                for part in response.parts
                if isinstance(part, ToolCallPart)
            ],
            instructions=INSTRUCTION,
        ),
    ]
    async with model.request_stream(messages, None, PARAMETERS) as stream:
        async for _ in stream:
            pass

    assert response.model_name == _HYDROGEN
    (call,) = scripted.requests[1].content_list[1].parts or ()
    assert call.thought_signature == b"sig"


@pytest.mark.parametrize(
    ("stored_name", "signature"),
    [
        pytest.param(f"{_HYDROGEN}-preview-12-2026", b"sig", id="dated-version"),
        pytest.param(_FLASH, b"skip_thought_signature_validator", id="other-model"),
        pytest.param(None, b"skip_thought_signature_validator", id="unnamed"),
    ],
)
async def test_a_stored_response_replays_its_signature_only_to_the_model_that_made_it(
    stored_name: str | None, signature: bytes
) -> None:
    """A stored response named after a dated version of the model replays its
    signature to that model. One named after another model, or after none, is
    sent with the dummy signature."""
    scripted = ScriptedGenai(
        [reply(call_part("lookup", {"key": "gh"}, signature=b"sig")), reply(text_part("Accra"))]
    )
    model = gemini_model(_HYDROGEN, client=scripted.client, budget=None, role="planner")
    stored = replace(await pai(model), model_name=stored_name)
    messages = [
        ModelRequest(parts=[UserPromptPart("Total ODA to Ghana?")], instructions=INSTRUCTION),
        stored,
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="lookup", content="ok", tool_call_id=part.tool_call_id)
                for part in stored.parts
                if isinstance(part, ToolCallPart)
            ],
            instructions=INSTRUCTION,
        ),
    ]
    async with model.request_stream(messages, None, PARAMETERS) as stream:
        async for _ in stream:
            pass

    (call,) = scripted.requests[1].content_list[1].parts or ()
    assert call.thought_signature == signature


async def test_a_switched_call_s_span_carries_the_fallback_s_usage_and_names_the_abandoned(
    exported_spans: InMemorySpanExporter,
) -> None:
    """A call Gemini ended on a malformed function call is sent again. When
    that second attempt misses its first chunk, the span the fallback serves
    carries the fallback's usage alone, and the discarded attempt's usage as
    `dfo.model.abandoned_usage`."""
    scripted = ScriptedGenai(
        [
            malformed_call_reply(usage=usage_metadata(prompt=10, candidates=2)),
            Reply(chunks=[[text_part("stalled")]], stall_s=5.0),
            reply(text_part("Accra"), usage=usage_metadata(prompt=20, candidates=3)),
        ]
    )
    model = gemini_model(
        _HYDROGEN,
        client=scripted.client,
        budget=budget_with(first_chunk_s=0.05, fallback_model=_FLASH),
        role="planner",
    )

    with trace.get_tracer(__name__).start_as_current_span("chat"):
        await pai(model)

    (span,) = exported_spans.get_finished_spans()
    attributes = span.attributes or {}
    assert [request.model for request in scripted.requests] == [_HYDROGEN, _HYDROGEN, _FLASH]
    assert json.loads(cast(str, attributes["langfuse.observation.usage_details"])) == {
        "input": 20,
        "output": 3,
    }
    assert json.loads(cast(str, attributes["dfo.model.abandoned_usage"])) == {
        "input": 10,
        "output": 2,
    }


@pytest.mark.parametrize(
    ("budget", "code", "sent"),
    [
        pytest.param({"model_calls_max": 0}, StopCode.TURN_MODEL_CALLS_SPENT, 0, id="call-cap"),
        pytest.param({"wall_s": 0.0}, StopCode.TURN_WALL_TIME_SPENT, 0, id="wall"),
        pytest.param(
            {"model_time_s": 0.05, "first_chunk_s": 0.01},
            StopCode.TURN_MODEL_TIME_SPENT,
            2,
            id="model-time",
        ),
    ],
)
async def test_each_bound_closes_the_call_with_its_code(
    budget: dict[str, Any], code: StopCode, sent: int
) -> None:
    # Each stream stalls past every bound. The first stall spends the resend.
    script = [Reply(chunks=[[text_part("x")]], stall_s=5.0)] * 2
    pai_scripted = ScriptedGenai(script)
    pai_budget = budget_with(**budget)

    response = await pai(
        gemini_model(MODEL, client=pai_scripted.client, budget=pai_budget, role="planner")
    )

    assert len(pai_scripted.requests) == sent
    assert pai_budget.closed == {"code": code, "detail": {}}
    assert _pai_text(response) == refusal_sentence({"code": code})


# How each call ended, on the call's span, for both agents' models: Gemini's
# finish reason, `none` when the stream carried none, and the exception's class
# when the call raised. A row's replies are the call's attempts.
_ENDINGS = [
    pytest.param([reply(text_part("Accra"))], "STOP", None, id="stop-without-usage"),
    pytest.param(
        [reply(text_part("Accra"), finish_reason=None)], "none", None, id="no-finish-reason"
    ),
    pytest.param(
        [malformed_call_reply(), reply(text_part("Accra"))], "STOP", None, id="malformed-resent"
    ),
    pytest.param(
        [reply(text_part("Accra"), finish_reason=types.FinishReason.MAX_TOKENS)],
        "MAX_TOKENS",
        None,
        id="max-tokens",
    ),
    pytest.param([Reply(open_error=client_error(400))], None, "ClientError", id="refused-at-open"),
    pytest.param(
        [Reply(chunks=[[text_part("Ac")], [text_part("cra")]], cut_after=1)],
        None,
        "StreamCutError",
        id="cut-mid-stream",
    ),
]


@pytest.mark.parametrize(
    "stream",
    [{"role": "planner"}, {"role": "orchestrator", "passes_text": True}],
)
@pytest.mark.parametrize(("replies", "finish", "error"), _ENDINGS)
async def test_each_call_records_how_it_ended_on_its_span(
    stream: dict[str, Any],
    replies: list[Reply],
    finish: str | None,
    error: str | None,
    exported_spans: InMemorySpanExporter,
) -> None:
    scripted = ScriptedGenai(replies)
    model = gemini_model(MODEL, client=scripted.client, budget=budget_with(), **stream)

    with trace.get_tracer(__name__).start_as_current_span("chat"):
        if error is None:
            await pai(model)
        else:
            with pytest.raises(Exception):  # noqa: B017 -- Pydantic AI maps the error
                await pai(model)

    (span,) = exported_spans.get_finished_spans()
    attributes = span.attributes or {}
    assert attributes.get("dfo.model.finish_reason") == finish
    assert attributes.get("dfo.model.error") == error
    assert len(scripted.requests) == len(replies)


async def test_after_response_sees_the_reported_usage_and_its_turn_replaces_the_response() -> None:
    usage = usage_metadata(prompt=40, cached=30, candidates=5)
    scripted = ScriptedGenai([reply(call_part("lookup", {"key": "gh"}), usage=usage)])
    replacement = types.Content(role="model", parts=[text_part("Asked instead.")])
    after = After(replace=replacement)

    response = await pai(
        gemini_model(
            MODEL,
            client=scripted.client,
            budget=budget_with(),
            after_response=after,
            role="planner",
        )
    )

    assert after.calls == [(None, usage)]
    assert [type(part) for part in response.parts] == [TextPart]
    assert _pai_text(response) == "Asked instead."
    assert response.usage.input_tokens == 40


async def test_every_request_carries_the_model_retries() -> None:
    scripted = ScriptedGenai([reply(text_part("Accra"))])

    await pai(gemini_model(MODEL, client=scripted.client, budget=budget_with(), role="planner"))

    http_options = scripted.requests[0].generate_config.http_options
    assert http_options is not None
    assert http_options.retry_options == model_retry_options()


_UNAVAILABLE = {"error": {"code": 503, "status": "UNAVAILABLE"}}
_ACCRA = {
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "Accra"}]}, "finishReason": "STOP"}
    ]
}


async def test_a_503_is_retried_by_google_genai_before_the_planner_sees_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The fault goes in under google-genai's retry loop, so the attempts counted
    # are the ones the SDK makes. A client built without retry options makes
    # one attempt, so the retries are the ones each request carries.
    sent: list[dict[str, Any]] = []

    async def answer(
        self: Any, http_request: _api_client.HttpRequest, stream: bool = False, **_: Any
    ) -> _api_client.HttpResponse:
        sent.append(cast(dict[str, Any], http_request.data))
        if len(sent) < 3:
            raise errors.ServerError(503, _UNAVAILABLE)
        return _api_client.HttpResponse({}, [json.dumps(_ACCRA)])

    async def no_wait(seconds: float) -> None:
        del seconds

    monkeypatch.setattr(_api_client.BaseApiClient, "_async_request_once", answer)
    monkeypatch.setattr(asyncio, "sleep", no_wait)
    model = gemini_model(MODEL, client=Client(api_key="test-key"), budget=None, role="planner")

    response = await pai(model)

    assert len(sent) == 3
    assert _pai_text(response) == "Accra"


async def test_a_non_streamed_request_refuses() -> None:
    scripted = ScriptedGenai([reply(text_part("Accra"))])
    model = gemini_model(MODEL, client=scripted.client, budget=budget_with(), role="planner")

    with pytest.raises(TypeError, match="streams every request"):
        await model.request(
            [ModelRequest(parts=[UserPromptPart("hi")])], None, ModelRequestParameters()
        )
    assert scripted.requests == []


async def test_a_call_sent_without_an_id_is_stored_under_a_client_id_and_replayed_without_it() -> (
    None
):
    scripted = ScriptedGenai(
        [reply(call_part("lookup", {"key": "gh"}), call_part("lookup", id="sent")), reply()]
    )
    model = gemini_model(MODEL, client=scripted.client, budget=None, role="planner")

    response = await pai(model)
    calls = [part for part in response.parts if isinstance(part, ToolCallPart)]
    messages = [
        ModelRequest(parts=[UserPromptPart("Total ODA to Ghana?")], instructions=INSTRUCTION),
        response,
        ModelRequest(
            parts=[
                ToolReturnPart(tool_name="lookup", content="ok", tool_call_id=call.tool_call_id)
                for call in calls
            ]
        ),
    ]
    async with model.request_stream(messages, None, PARAMETERS) as stream:
        async for _ in stream:
            pass

    given = calls[0].tool_call_id
    assert given.startswith(CLIENT_CALL_ID_PREFIX)
    assert calls[1].tool_call_id == "sent"
    replayed = scripted.requests[1].content_list
    assert [part.function_call.id for part in replayed[1].parts or [] if part.function_call] == [
        None,
        "sent",
    ]
    assert [
        part.function_response.id for part in replayed[2].parts or [] if part.function_response
    ] == [None, "sent"]
    # Only the contents that held a client id were copied to strip it; the
    # user's message goes on as `GoogleModel` built it.
    assert [type(content) for content in scripted.requests[1].contents] == [
        dict,
        types.Content,
        types.Content,
    ]


_SIGNED = thought_part("weighed the sources", signature=b"sig")
_UNSIGNED = thought_part("thinking aloud", signature=None)
_ANSWER = text_part("Accra")
_MORE = thought_part("and more", signature=None)


@pytest.mark.parametrize(
    ("chunks", "thoughts", "text", "calls"),
    [
        pytest.param(
            [[_SIGNED], [_UNSIGNED], [_ANSWER]],
            [("weighed the sourcesthinking aloud", True)],
            "Accra",
            [],
            id="signed-then-unsigned-chunk",
        ),
        pytest.param(
            [[_UNSIGNED], [_SIGNED], [_ANSWER]],
            [("thinking aloudweighed the sources", True)],
            "Accra",
            [],
            id="unsigned-then-signed-chunk",
        ),
        pytest.param([[_UNSIGNED], [_MORE], [_ANSWER]], [], "Accra", [], id="unsigned-run"),
        pytest.param(
            [[_UNSIGNED], [_ANSWER], [_SIGNED]],
            [("weighed the sources", True)],
            "Accra",
            [],
            id="split-by-text",
        ),
        pytest.param(
            [[_UNSIGNED], [call_part("lookup", {"key": "gh"}, signature=b"call")]],
            [],
            "",
            ["lookup"],
            id="before-a-call",
        ),
        pytest.param(
            [[_UNSIGNED], [_MORE]], [("thinking aloudand more", False)], "", [], id="only-unsigned"
        ),
    ],
)
async def test_a_response_reaches_the_agent_with_the_thoughts_the_rule_keeps(
    chunks: list[list[types.Part]],
    thoughts: list[tuple[str, bool]],
    text: str,
    calls: list[str],
) -> None:
    """Consecutive thought chunks merge into one part, signed when any chunk of
    them is. The rule then drops each merged unsigned one unless nothing else is
    left. The planner keeps `thoughts` (each part's text and whether it is
    signed), `text` and `calls`."""
    scripted = ScriptedGenai([Reply(chunks=chunks)])

    response = without_unsigned_thoughts(
        await pai(gemini_model(MODEL, client=scripted.client, budget=budget_with(), role="planner"))
    )

    assert [
        (part.content, bool(part.provider_details))
        for part in response.parts
        if isinstance(part, ThinkingPart)
    ] == thoughts
    assert _pai_text(response) == text
    assert [part.tool_name for part in response.parts if isinstance(part, ToolCallPart)] == calls


# --- The request in its canonical form ------------------------------------------------


def _declared(schema: dict[str, Any] | None) -> types.Tool:
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(name="lookup", description="d", parameters_json_schema=schema)
        ]
    )


def _expected_config(**overrides: Any) -> types.GenerateContentConfig:
    """The config Pydantic AI builds on `GEMINI_PROFILE`, less `overrides`."""
    fields: dict[str, Any] = {
        "system_instruction": types.Content(role="user", parts=[types.Part(text="Plan.")]),
        "tools": [_declared({"type": "object", "properties": {}})],
        "tool_config": types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO
            )
        ),
        "response_modalities": [types.Modality.TEXT],
    }
    return types.GenerateContentConfig(**{**fields, **overrides})


@pytest.mark.parametrize(
    "schema",
    [
        pytest.param(
            {"type": "object", "properties": {}, "additionalProperties": False},
            id="not-the-empty-object",
        ),
        pytest.param({"type": "object"}, id="without-properties"),
    ],
)
def test_the_canonical_form_keeps_a_parameters_schema_that_is_not_the_empty_object(
    schema: dict[str, Any],
) -> None:
    rewritten = in_canonical_form(_expected_config(tools=[_declared(schema)]))

    assert rewritten.tools == [_declared(schema)]


def _instruction(*texts: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text) for text in texts])


# The notes Pydantic AI adds when the history holds text that looks like one of
# its frames. `harness.agents.models.gemini_agent.GeminiModel` sends them in the contents.
_ANNOUNCEMENT = lookalike_note_announcement(system_role=True)
_USER_NOTE = lookalike_frame_note("user", preceding=True, tags=["system"], system_role=True)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param(
            "tools",
            [_declared(None), types.Tool(google_search=types.GoogleSearch())],
            id="tools-beside-a-non-function-tool",
        ),
        pytest.param("tools", None, id="no-tools"),
        pytest.param("tool_config", None, id="no-tool-config"),
        pytest.param("response_modalities", None, id="no-response-modalities"),
        pytest.param("system_instruction", None, id="no-instruction"),
        pytest.param(
            "tool_config",
            types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.VALIDATED
                )
            ),
            id="tool-config-validated",
        ),
        pytest.param(
            "tool_config",
            types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.AUTO, allowed_function_names=["lookup"]
                )
            ),
            id="tool-config-auto-with-allowed-names",
        ),
        pytest.param(
            "response_modalities",
            [types.Modality.TEXT, types.Modality.IMAGE],
            id="response-modalities-beyond-text",
        ),
        pytest.param(
            "system_instruction",
            types.Content(role="user", parts=[types.Part(text="Plan. "), types.Part(text="Then.")]),
            id="instruction-of-two-parts",
        ),
        pytest.param(
            "system_instruction",
            _instruction(_ANNOUNCEMENT, _USER_NOTE, "Plan."),
            id="instruction-after-pydantic-ai-notes",
        ),
        pytest.param(
            "system_instruction",
            types.Content(role="user", parts=[types.Part(text="Plan.", thought_signature=b"s")]),
            id="instruction-part-with-more-than-text",
        ),
    ],
)
def test_the_canonical_form_refuses_any_value_it_does_not_expect(field: str, value: Any) -> None:
    """Each rewrite takes only the exact value Pydantic AI sends today; anything
    else is refused, since a form Gemini would read differently must not be sent
    unseen."""
    config = _expected_config(**{field: value})

    with pytest.raises(UnexpectedRequestFormError):
        in_canonical_form(config)
