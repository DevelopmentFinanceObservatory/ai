"""What a Langfuse reader sees of a planner entry.

Each entry runs through the served planner over a scripted google-genai client
(`tests.test_planner_node`), and the planner's spans are
read the way Langfuse's OTLP ingestion reads them (`_seen`): the observation
type, name, model, session, input, output, usage, level and status message, the
completion start time, and the attributes the turn budget writes. What a
reader sees is checked against each entry's stored expectation
(`tests.support.agents.planner_expectations`).

The last test runs the real Langfuse exporter against a stand-in server
(`fake_langfuse`) to show the session and the trace name a turn sets reach the
planner's spans.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from common.telemetry.tracing import (
    TURN_SPAN_NAME,
    flush_telemetry,
    init_telemetry,
    turn_segment,
)
from harness.agents.models.gemini_model import gemini_model
from harness.agents.models.settings import AgentSettings
from harness.agents.planner.run import MINIMAL_AGENT_NAME as AGENT_NAME
from harness.turn.budget import COMPLETION_START_TIME, TurnBudget
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from testkit.harness.scripted_genai import (
    Reply,
    ScriptedGenai,
    call_part,
    malformed_call_reply,
    reply,
    thought_part,
)

from ..support.agents.gemini_model import (
    MODEL as _PLANNER_MODEL,
)
from ..support.agents.gemini_model import (
    pai,
)
from ..support.agents.planner_expectations import expect, expectation_name, shared
from ..support.agents.planner_host import KEY, ask_call
from ..support.agents.planner_node import (
    STREAMED,
    UNREAD,
    USAGE,
    refused_plan,
    run_planner_entry,
    texts,
)

_SESSION = "conv_01planner_spans"
# Where a span's conversation is the conversation the entry's turn ran in.
_THE_SESSION = "<the session>"

# Langfuse's `LangfuseOtelSpanAttributes` names a span carries.
_OBSERVATION_TYPE = "langfuse.observation.type"
_USAGE_DETAILS = "langfuse.observation.usage_details"
# The number of a call's attempts discarded for a malformed function call
# (`harness.agents.models.gemini_wire`).
_MALFORMED_DISCARDED = "dfo.model.malformed_attempts_discarded"

# The observation type Langfuse gives each GenAI operation
# (`ObservationTypeMapper`).
_TYPES = {
    "chat": "generation",
    "generate_content": "generation",
    "invoke_agent": "agent",
    "execute_tool": "tool",
}

# The `gen_ai.usage.*` keys Langfuse folds into input, output and the cache
# and reasoning buckets (`OtelIngestionProcessor.extractGenericGenAiUsageDetails`);
# any other key is a usage detail of its own, `details.` dropped.
_CACHE_READ_KEYS = ("cache_read.input_tokens", "details.cache_read_tokens")
_FOLDED_KEYS = {"input_tokens", "output_tokens", "reasoning.output_tokens", *_CACHE_READ_KEYS}


@pytest.fixture(autouse=True)
def _span_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """Message content on the spans, as `common.telemetry.tracing` sets it when a backend comes up."""
    monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_ONLY")


def _budget() -> TurnBudget:
    """A budget no entry here reaches, so each call runs under it and is timed."""
    return TurnBudget(model_time_s=60.0, model_calls_max=10, wall_s=60.0, first_chunk_s=30.0)


# --- Reading a span as Langfuse does ----------------------------------------------------


def _json(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) else value


def _generic_usage(attributes: Mapping[str, Any]) -> dict[str, int]:
    """The usage Langfuse derives from a span's `gen_ai.usage.*` attributes."""
    raw = {
        key.removeprefix("gen_ai.usage."): int(value)
        for key, value in attributes.items()
        if key.startswith("gen_ai.usage.")
    }
    if not raw:
        return {}
    usage = {key.removeprefix("details."): v for key, v in raw.items() if key not in _FOLDED_KEYS}
    cached = next((raw[key] for key in _CACHE_READ_KEYS if key in raw), None)
    reasoning = raw.get("reasoning.output_tokens")
    if "input_tokens" in raw:
        usage["input"] = max(raw["input_tokens"] - (cached or 0), 0)
    if "output_tokens" in raw:
        usage["output"] = max(raw["output_tokens"] - (reasoning or 0), 0)
    if cached is not None:
        usage["input_cached_tokens"] = cached
    if reasoning is not None:
        usage["output_reasoning_tokens"] = reasoning
    return usage


def _usage(attributes: Mapping[str, Any]) -> dict[str, int]:
    """The usage Langfuse records for a span: its usage details when it carries
    them, else what it derives from `gen_ai.usage.*`, with the total it adds as
    the sum of the rest."""
    usage = (
        _json(attributes[_USAGE_DETAILS])
        if _USAGE_DETAILS in attributes
        else _generic_usage(attributes)
    )
    return {**usage, "total": sum(usage.values())} if usage else {}


def _input_output(span: ReadableSpan) -> tuple[Any, Any]:
    """A span's input and output, by Langfuse's order of sources."""
    attributes = span.attributes or {}
    scope = span.instrumentation_scope.name if span.instrumentation_scope else ""
    if scope == "pydantic-ai" and (
        "pydantic_ai.all_messages" in attributes or "final_result" in attributes
    ):
        return _json(attributes.get("pydantic_ai.all_messages")), attributes.get("final_result")
    if "gen_ai.input.messages" in attributes or "gen_ai.output.messages" in attributes:
        system = _json(attributes.get("gen_ai.system_instructions"))
        messages = _json(attributes.get("gen_ai.input.messages"))
        return (system, messages), _json(attributes.get("gen_ai.output.messages"))
    if "gen_ai.tool.call.arguments" in attributes or "gen_ai.tool.call.result" in attributes:
        return (
            _json(attributes.get("gen_ai.tool.call.arguments")),
            _json(attributes.get("gen_ai.tool.call.result")),
        )
    return None, None


def _completion_start(attributes: Mapping[str, Any]) -> str | None:
    """Where Langfuse takes a span's completion start time from, if anywhere."""
    if COMPLETION_START_TIME in attributes:
        return "set"
    if "gen_ai.client.operation.time_to_first_chunk" in attributes:
        return "time to first chunk"
    return None


def _seen(span: ReadableSpan, session: str) -> dict[str, Any]:
    """What Langfuse shows a reader of `span`, a planner span of a run whose
    workflow ran in the conversation `session`."""
    attributes = span.attributes or {}
    conversation = attributes.get("gen_ai.conversation.id")
    input_, output = _input_output(span)
    return {
        "type": attributes.get(_OBSERVATION_TYPE)
        or _TYPES[str(attributes["gen_ai.operation.name"])],
        "name": attributes.get("gen_ai.tool.name") or attributes.get("logfire.msg") or span.name,
        "model": attributes.get("gen_ai.response.model") or attributes.get("gen_ai.request.model"),
        "session": _THE_SESSION if conversation == session else conversation,
        "agent": attributes.get("gen_ai.agent.name"),
        "input": input_,
        "output": output,
        "usage": _usage(attributes),
        "level": "ERROR" if span.status.status_code is StatusCode.ERROR else None,
        "status_message": span.status.description,
        "error_type": attributes.get("error.type"),
        "completion_start": _completion_start(attributes),
        "tool_definitions": _json(attributes.get("gen_ai.tool.definitions")),
        "budget": {
            key: (value if key == "dfo.model.thoughts_token_count" else "timed")
            for key, value in attributes.items()
            if key.startswith("dfo.model.")
        },
    }


def _stored(seen: Sequence[dict[str, Any]], tools: str = "span_tools") -> list[dict[str, Any]]:
    """`seen`, the planner's spans, as their stored expectation holds
    them: the system instruction of each model call, and of each turn put in a
    call's place, stored once as `span_instruction`, and its tool definitions
    as `tools` (`planner_expectations.shared`)."""
    stored = []
    for span in seen:
        if span["type"] not in {"generation", "span"} or span["input"] is None:
            stored.append(span)
            continue
        system, messages = span["input"]
        definitions = span["tool_definitions"]
        stored.append(
            {
                **span,
                "input": [shared(system, "span_instruction"), messages],
                "tool_definitions": None if definitions is None else shared(definitions, tools),
            }
        )
    return stored


# --- Running an entry -------------------------------------------------------------------


async def _spans(
    replies: Sequence[Reply], exporter: InMemorySpanExporter, *, surface: Any = None
) -> list[Any]:
    """What Langfuse shows of the planner's spans in the entry that `replies` script,
    in the order they started."""
    exporter.clear()
    await run_planner_entry(replies, budget=_budget, surface=surface)
    spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time or 0)
    session = KEY.conversation_id
    return [
        _seen(span, session)
        for span in spans
        if (span.attributes or {}).get("gen_ai.agent.name") == AGENT_NAME
    ]


def _ask(id: str) -> Reply:
    return reply(ask_call("Which donor do you mean?", id=id), usage=USAGE)


class _Raising:
    """A tool surface whose every call raises, which ends the run on a tool failure."""

    async def list_tools(self) -> list[Any]:
        return []

    async def call_tool(self, **_: Any) -> Any:
        raise RuntimeError("get_skill broke")


# The replies of each entry whose spans are stored, and the surface it runs over.
_ENTRIES: dict[str, tuple[list[Reply], Any]] = {
    # A refused plan, then a question that ends the run.
    "refused-then-ask": ([reply(refused_plan("p1"), usage=USAGE), _ask("a1")], None),
    # A tool that raises ends the run on a refusal.
    "tool-raises": (
        [reply(call_part("get_skill", {"skill_id": "faq"}, id="s1"), usage=USAGE)],
        _Raising(),
    ),
}


# --- Tests ------------------------------------------------------------------------------


@pytest.mark.parametrize("entry", list(_ENTRIES))
async def test_langfuse_shows_each_entry_as_stored(
    exported_spans: InMemorySpanExporter,
    entry: str,
    request: pytest.FixtureRequest,
) -> None:
    replies, surface = _ENTRIES[entry]

    shown = await _spans(replies, exported_spans, surface=surface)

    assert [seen["type"] for seen in shown].count("generation") >= 1
    expect(expectation_name(request), _stored(shown))


async def test_a_reply_streamed_in_chunks_is_one_merged_message(
    exported_spans: InMemorySpanExporter, request: pytest.FixtureRequest
) -> None:
    """A reply streamed as a signed and an unsigned thought chunk, two text
    chunks, a call and a usage-only chunk is one output message: the thoughts
    merged as one thinking part, the text as one text part, the call, and the
    finish reason `stop`."""
    shown = await _spans([STREAMED["thoughts-text-and-call"], *texts()], exported_spans)

    generation = next(seen for seen in shown if seen["type"] == "generation")
    assert generation["output"] == [
        {
            "role": "assistant",
            "parts": [
                {"type": "thinking", "content": "Weighing the sources and the years."},
                {"type": "text", "content": "Planning now."},
                {"type": "tool_call", "id": "p1", "name": "plan", "arguments": UNREAD},
            ],
            "finish_reason": "stop",
        }
    ]
    expect(expectation_name(request), _stored(shown))


async def test_each_calls_usage_is_counted_once(exported_spans: InMemorySpanExporter) -> None:
    """Each generation's usage is Gemini's, split as Langfuse splits it. Read from
    the `gen_ai.usage.*` attributes alone, the planner's total would count the
    cached and thought tokens twice."""
    shown = await _spans(
        [
            reply(refused_plan("p1"), usage=USAGE),
            reply(refused_plan("p2"), usage=USAGE),
            _ask("a1"),
        ],
        exported_spans,
    )
    calls = [
        span.attributes or {}
        for span in exported_spans.get_finished_spans()
        if (span.attributes or {}).get("gen_ai.operation.name") == "chat"
    ]

    usage = {
        "input": 80,
        "output": 9,
        "input_cached_tokens": 40,
        "output_reasoning_tokens": 4,
        "total": 133,
    }
    assert [seen["usage"] for seen in shown if seen["type"] == "generation"] == [usage] * 3
    assert [_usage(call) for call in calls] == [usage] * 3
    assert sum(_generic_usage(calls[0]).values()) == usage["total"] + 40 + 4
    assert [_MALFORMED_DISCARDED in call for call in calls] == [False] * 3


async def test_a_resent_calls_span_carries_both_attempts_usage(
    exported_spans: InMemorySpanExporter,
) -> None:
    """A reply Gemini ended on a function call it could not parse is discarded and
    the request sent again within one call. The call's span carries the usage
    summed over both replies and counts the one discarded attempt."""
    exported_spans.clear()
    await run_planner_entry([malformed_call_reply(usage=USAGE), _ask("a1")], budget=_budget)
    (call,) = [
        span.attributes or {}
        for span in exported_spans.get_finished_spans()
        if (span.attributes or {}).get("gen_ai.operation.name") == "chat"
    ]

    assert _usage(call) == {
        "input": 160,
        "output": 18,
        "input_cached_tokens": 80,
        "output_reasoning_tokens": 8,
        "total": 266,
    }
    assert call[_MALFORMED_DISCARDED] == 1


async def test_a_call_closed_unsent_after_a_sent_attempt_without_usage_stays_a_generation(
    exported_spans: InMemorySpanExporter,
) -> None:
    """The first attempt is sent, ends malformed with no usage metadata, and is
    retried. The call cap closes the retry before it sends. The span carries a
    sent attempt, so it stays a generation."""
    scripted = ScriptedGenai([malformed_call_reply(usage=None)])
    model = gemini_model(
        _PLANNER_MODEL,
        client=scripted.client,
        budget=TurnBudget(model_time_s=60.0, model_calls_max=1, wall_s=60.0, first_chunk_s=30.0),
        role="planner",
    )

    with trace.get_tracer(__name__).start_as_current_span("chat"):
        await pai(model)

    (span,) = exported_spans.get_finished_spans()
    assert len(scripted.requests) == 1
    assert _OBSERVATION_TYPE not in (span.attributes or {})


@pytest.mark.parametrize("capture", ["SPAN_ONLY", "EVENT_ONLY", "NO_CONTENT", None])
async def test_a_dropped_thought_summary_reaches_a_span_only_with_span_content(
    exported_spans: InMemorySpanExporter,
    monkeypatch: pytest.MonkeyPatch,
    capture: str | None,
    request: pytest.FixtureRequest,
) -> None:
    """An unsigned thought summary, which the planner keeps from no response, is in
    its generation's output as a thinking part when message content is on the
    spans. With content kept off the spans (in events only, off, or the variable
    unset) no span carries it."""
    if capture is None:
        monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")
    else:
        monkeypatch.setenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", capture)
    thought = "I weigh the two debt sources, sentinel-7f3a."
    replies = [
        reply(
            thought_part(thought, signature=None),
            ask_call("Which donor do you mean?", id="a1"),
            usage=USAGE,
        )
    ]
    exported_spans.clear()
    await run_planner_entry(replies, budget=_budget)
    spans = exported_spans.get_finished_spans()
    (call,) = [
        span.attributes or {}
        for span in spans
        if (span.attributes or {}).get("gen_ai.operation.name") == "chat"
    ]
    outputs = _json(call.get("gen_ai.output.messages"))
    carrying = [
        (span.name, key)
        for span in spans
        for key, value in (span.attributes or {}).items()
        if "sentinel-7f3a" in str(value)
    ]

    if capture != "SPAN_ONLY":
        assert carrying == []
        return
    assert outputs[0]["parts"][0] == {"type": "thinking", "content": thought}
    expect(expectation_name(request), outputs)


def _attribute(span: Any, key: str) -> Any:
    for attribute in span.attributes:
        if attribute.key == key:
            return getattr(attribute.value, attribute.value.WhichOneof("value"))
    return None


async def test_the_turns_session_and_trace_name_reach_the_planners_spans(
    fake_langfuse: Any,
) -> None:
    """Exported through the real Langfuse SDK and its span filter, the planner's
    spans reach the wire from the `pydantic-ai` scope, with the turn's session and
    trace name."""
    init_telemetry(service_name="harness")
    fake_langfuse.exports.clear()
    with turn_segment("trace-planner", session_id=_SESSION):
        await run_planner_entry(_ENTRIES["refused-then-ask"][0], budget=_budget)
    await flush_telemetry()
    exported = [
        (scope, span)
        for scope, span in fake_langfuse.scoped_spans()
        if _attribute(span, "gen_ai.agent.name") == AGENT_NAME
    ]

    model = AgentSettings().planner_model_name
    assert {scope for scope, _ in exported} == {"pydantic-ai"}
    assert sorted(span.name for _, span in exported) == [
        f"chat {model}",
        f"chat {model}",
        "execute_tool ask_user",
        "execute_tool plan",
        f"invoke_agent {AGENT_NAME}",
    ]
    for _, span in exported:
        assert _attribute(span, "session.id") == _SESSION, span.name
        assert _attribute(span, "langfuse.trace.name") == TURN_SPAN_NAME, span.name
