"""The title's model call: what it sends, how its reply is cleaned, and how it
ends. The genai client is faked throughout."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest
from common.service.logging import JSON_FIELDS
from google.genai import errors, types
from harness.agents.models import title as title_
from harness.agents.models.title import (
    TITLE_AGENT_NAME,
    TITLE_INSTRUCTION,
    PromptBlockedError,
    TitleWriter,
    clean_title,
)
from harness.pipeline.surface.context import ModelCall, current_model_usage
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from ...support.studio.generative_edit import FakeClient

QUESTION = "and for Uganda?"


@pytest.mark.parametrize(
    ("reply", "title"),
    [
        ("Health aid to Kenya", "Health aid to Kenya"),
        ("  Health aid to Kenya.\nSecond line", "Health aid to Kenya"),
        ('"Health aid to Kenya."', "Health aid to Kenya"),
        ("\u201cHealth aid to Kenya\u201d.", "Health aid to Kenya"),
        ("'Kenya's debt'", "Kenya's debt"),
        ('"Leave no one behind" spending', '"Leave no one behind" spending'),
        ("x" * 80, "x" * 80),
        ("x" * 81, None),
        ("", None),
        (' "." ', None),
        ("Aid from the U.S.", "Aid from the U.S."),
        ('"Aid from the U.S.".', "Aid from the U.S."),
        ("Aid\x00to Kenya", None),
        ("Aide \u00e0 la sant\u00e9\u00a0: Kenya", "Aide \u00e0 la sant\u00e9 : Kenya"),
        ("\u06a9\u0645\u06a9\u200c\u0647\u0627", "\u06a9\u0645\u06a9\u200c\u0647\u0627"),
        ("Aid to \u202eKenya", None),
    ],
)
def test_a_reply_is_cut_to_one_clean_line_or_dropped(reply: str, title: str | None) -> None:
    assert clean_title(reply) == title


async def test_the_call_sets_the_latest_question_apart_and_reports_its_usage(
    exported_spans: InMemorySpanExporter,
) -> None:
    usage = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=100, candidates_token_count=6
    )
    client: Any = FakeClient("Health aid to Uganda.", usage)
    heard: list[ModelCall] = []
    token = current_model_usage.set(heard.append)
    try:
        title = await TitleWriter(model_names=["test-model"], client=lambda: client)(
            QUESTION, ["Health aid to Kenya", "Since 2015"], "Health aid to Kenya and Mali"
        )
    finally:
        current_model_usage.reset(token)

    assert title == "Health aid to Uganda"
    assert client.aio.models.contents == [
        "Current title:\nHealth aid to Kenya and Mali\n\n"
        "Earlier questions, oldest first:\n- Health aid to Kenya\n- Since 2015\n\n"
        f"Latest question:\n{QUESTION}"
    ]
    [config] = client.aio.models.configs
    assert config.system_instruction == TITLE_INSTRUCTION
    assert config.thinking_config.thinking_level is types.ThinkingLevel.MINIMAL
    assert 0 < config.max_output_tokens < 200
    assert config.http_options.retry_options.attempts == 1
    # Gemini refuses a request whose deadline is under 10 s.
    assert config.http_options.timeout >= 10_000
    assert heard == [ModelCall(role="title", model="test-model", usage=usage)]
    [span] = [s for s in exported_spans.get_finished_spans() if s.name == "chat test-model"]
    attributes = dict(span.attributes or {})
    assert attributes["gen_ai.agent.name"] == TITLE_AGENT_NAME
    assert attributes["gen_ai.usage.output_tokens"] == 6
    assert "Uganda" not in repr(attributes)


async def test_a_call_past_its_limit_is_cut(
    monkeypatch: pytest.MonkeyPatch, exported_spans: InMemorySpanExporter
) -> None:
    client: Any = FakeClient("")

    async def hangs(**kwargs: Any) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(client.aio.models, "generate_content", hangs)
    monkeypatch.setattr(title_, "TITLE_LIMIT_S", 0.01)

    with pytest.raises(TimeoutError):
        await TitleWriter(model_names=["test-model"], client=lambda: client)(QUESTION, [], None)

    [span] = [s for s in exported_spans.get_finished_spans() if s.name == "chat test-model"]
    assert dict(span.attributes or {})["dfo.model.error"] == "TimeoutError"


async def test_an_error_that_quotes_the_request_leaves_no_text_on_the_span(
    exported_spans: InMemorySpanExporter,
) -> None:
    def keyless() -> Any:
        raise ValueError(f"refused: {QUESTION}")

    with pytest.raises(ValueError, match="refused"):
        await TitleWriter(model_names=["test-model"], client=keyless)(QUESTION, [], None)

    [span] = [s for s in exported_spans.get_finished_spans() if s.name == "chat test-model"]
    assert QUESTION not in span.to_json()


@pytest.mark.parametrize("fault", ["error", "hang", "no title"])
async def test_a_failed_call_is_made_once_more_on_the_fallback_model(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, fault: str
) -> None:
    client: Any = FakeClient("Health aid to Uganda")
    wordy: Any = FakeClient("x" * 81)
    answers, asked = client.aio.models.generate_content, []

    async def spent(*, model: str, **kwargs: Any) -> Any:
        asked.append(model)
        if model == "first" and fault == "hang":
            await asyncio.Event().wait()
        if model == "first" and fault == "no title":
            return await wordy.aio.models.generate_content(model=model, **kwargs)
        if model == "first":
            raise errors.ClientError(429, {"error": {"message": f"quota for {QUESTION}"}})
        return await answers(model=model, **kwargs)

    monkeypatch.setattr(client.aio.models, "generate_content", spent)
    monkeypatch.setattr(title_, "TITLE_LIMIT_S", 0.05)

    title = await TitleWriter(model_names=["first", "second"], client=lambda: client)(
        QUESTION, [], None
    )

    assert (title, asked) == ("Health aid to Uganda", ["first", "second"])
    assert [getattr(record, JSON_FIELDS) for record in caplog.records] == {
        "error": [{"model": "first", "error": "ClientError", "status": 429}],
        "hang": [{"model": "first", "error": "TimeoutError"}],
        "no title": [],
    }[fault]
    assert QUESTION not in caplog.text


def _replies(client: Any, monkeypatch: pytest.MonkeyPatch, first: dict[str, Any]) -> list[str]:
    """Have `client` answer the model `first` with a response built from the fields
    in `first` and any other model as before, and return the models asked, in order."""
    answers, asked = client.aio.models.generate_content, []

    async def generate(*, model: str, **kwargs: Any) -> Any:
        asked.append(model)
        if model == "first":
            return types.GenerateContentResponse(**first)
        return await answers(model=model, **kwargs)

    monkeypatch.setattr(client.aio.models, "generate_content", generate)
    return asked


async def test_a_blocked_prompt_is_sent_to_no_other_model(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Any = FakeClient("Health aid to Uganda")
    blocked = types.GenerateContentResponsePromptFeedback(
        block_reason=types.BlockedReason.PROHIBITED_CONTENT
    )
    asked = _replies(client, monkeypatch, {"prompt_feedback": blocked})

    with pytest.raises(PromptBlockedError):
        await TitleWriter(model_names=["first", "second"], client=lambda: client)(
            QUESTION, [], None
        )

    assert asked == ["first"]


@pytest.mark.parametrize(
    "reason", [types.FinishReason.MAX_TOKENS, types.FinishReason.SAFETY], ids=lambda r: r.name
)
async def test_a_reply_that_did_not_run_to_its_end_is_no_title(
    monkeypatch: pytest.MonkeyPatch, reason: types.FinishReason
) -> None:
    client: Any = FakeClient("Health aid to Uganda")
    cut = types.Candidate(
        content=types.Content(role="model", parts=[types.Part(text="Health aid to")]),
        finish_reason=reason,
    )
    asked = _replies(client, monkeypatch, {"candidates": [cut]})

    title = await TitleWriter(model_names=["first", "second"], client=lambda: client)(
        QUESTION, [], None
    )

    assert (title, asked) == ("Health aid to Uganda", ["first", "second"])


async def test_first_calls_at_once_build_one_client_off_the_loop_and_aclose_closes_it() -> None:
    client: Any = FakeClient("Health aid to Uganda")
    built: list[int] = []
    closed: list[str] = []

    async def aclose() -> None:
        closed.append("aio")

    client.aio.aclose = aclose
    client.close = lambda: closed.append("sync")

    def build() -> Any:
        built.append(threading.get_ident())
        time.sleep(0.02)
        return client

    writer = TitleWriter(model_names=["test-model"], client=build)
    await writer.aclose()
    assert closed == []

    # A call cut while the client is built leaves it to the others.
    cut = asyncio.create_task(writer(QUESTION, [], None))
    await asyncio.sleep(0.005)
    cut.cancel()
    await asyncio.gather(*(writer(QUESTION, [], None) for _ in range(3)))
    await writer.aclose()

    assert len(built) == 1
    assert built != [threading.get_ident()]
    assert closed == ["aio", "sync"]


async def test_a_client_that_failed_to_build_is_built_again() -> None:
    client: Any = FakeClient("Health aid to Uganda")
    builds = iter([OSError("no key"), client])

    def build() -> Any:
        built = next(builds)
        if isinstance(built, Exception):
            raise built
        return built

    writer = TitleWriter(model_names=["test-model"], client=build)

    with pytest.raises(OSError, match="no key"):
        await writer(QUESTION, [], None)
    assert await writer(QUESTION, [], None) == "Health aid to Uganda"


async def test_a_writer_cancelled_on_its_first_model_asks_no_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: Any = FakeClient("Health aid to Uganda")
    asked: list[str] = []
    waiting = asyncio.Event()

    async def hangs(*, model: str, **kwargs: Any) -> None:
        asked.append(model)
        waiting.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(client.aio.models, "generate_content", hangs)
    writer = TitleWriter(model_names=["first", "second"], client=lambda: client)
    task = asyncio.create_task(writer(QUESTION, [], None))
    await waiting.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert asked == ["first"]
