"""One request's bounds on its model calls, applied to each streamed Gemini call.

The route sets one `TurnBudget` in `current_turn_budget` before the stream starts, so the
orchestrator's and the planner's calls share it. A call that finds a bound spent, or that a bound
cuts, makes no further request and ends on a `Closing`.

Only the first call to miss the first-chunk deadline is sent again, since a provider's slow period
defeats a retry. With a fallback model it is sent there, and so is every later call of the request.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any

from google.genai import types
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from harness.cards.plan_card.sentence_tables import StopCode, refusal_sentence
from harness.settings import Settings

logger = logging.getLogger(__name__)

# Langfuse reads a generation's time to first token from this key. It is spelled out so this module
# does not import the Langfuse client.
COMPLETION_START_TIME = "langfuse.observation.completion_start_time"

type Chunk = types.GenerateContentResponse


@dataclass(frozen=True, slots=True)
class ModelSwitched:
    model: str
    waited_s: float


class FirstChunkLate(Exception):  # noqa: N818 - names the event, as `TimeoutError` does
    """A call missed its first-chunk deadline and the request switched to the fallback. Nothing
    reached the caller, which must send the same messages to `TurnBudget.fallback_model`.
    """


class TurnBudget:
    """The bounds of one request and what its calls have spent of them.

    With `fallback_model` `None`, a call that misses its first-chunk deadline is resent to the same
    model. `clock` replaces `time.monotonic` in tests, but the cuts wait on the event loop's clock.
    """

    def __init__(
        self,
        *,
        model_time_s: float,
        model_calls_max: int,
        wall_s: float,
        first_chunk_s: float,
        fallback_model: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model_time_s = model_time_s
        self.model_calls_max = model_calls_max
        self.wall_s = wall_s
        self.first_chunk_s = first_chunk_s
        self.fallback_model = fallback_model
        self.clock = clock
        self.started_at = clock()
        self.model_time_spent = 0.0
        self.model_calls = 0
        # Set once a call has been resent after its first-chunk deadline. No later call is resent.
        self.retry_spent = False
        self.closed: dict[str, Any] | None = None
        self.on_fallback = False
        self.fallback_waited_s: float | None = None
        self.listener: Callable[[ModelSwitched], None] | None = None

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        fallback_model: str | None,
        clock: Callable[[], float] = time.monotonic,
    ) -> TurnBudget:
        return cls(
            model_time_s=settings.turn_model_time_s,
            model_calls_max=settings.turn_model_calls_max,
            wall_s=settings.turn_wall_s,
            first_chunk_s=settings.model_first_chunk_s,
            fallback_model=fallback_model,
            clock=clock,
        )

    def wall_left(self) -> float:
        return self.wall_s - (self.clock() - self.started_at)

    def model_time_left(self) -> float:
        """Counts the waits of a call in flight."""
        return self.model_time_s - self.model_time_spent

    def spent_bound(self) -> StopCode | None:
        if self.wall_left() <= 0:
            return StopCode.TURN_WALL_TIME_SPENT
        if self.model_time_left() <= 0:
            return StopCode.TURN_MODEL_TIME_SPENT
        if self.model_calls >= self.model_calls_max:
            return StopCode.TURN_MODEL_CALLS_SPENT
        return None

    def switch(self, *, waited_s: float) -> None:
        """Move the request to `fallback_model` and tell `listener`. The abandoned call is not
        counted, because `bounded_by` counts the fallback call. A listener that raises is logged,
        so the status line cannot fail the call.
        """
        assert self.fallback_model is not None
        self.on_fallback = True
        self.retry_spent = True
        self.fallback_waited_s = waited_s
        self.model_calls -= 1
        if self.listener is None:
            return
        try:
            self.listener(ModelSwitched(model=self.fallback_model, waited_s=waited_s))
        except Exception:
            logger.warning("telling the listener of a model switch failed", exc_info=True)

    def close(self, code: StopCode) -> None:
        """Record the first bound that closed a call."""
        if self.closed is None:
            self.closed = {"code": code, "detail": {}}


current_turn_budget: ContextVar[TurnBudget | None] = ContextVar("current_turn_budget", default=None)


def start_turn_budget(settings: Settings, *, fallback_model: str | None) -> TurnBudget:
    """Call this in the route's task before the stream starts, so the run and every task it spawns
    inherit it.
    """
    budget = TurnBudget.from_settings(settings, fallback_model=fallback_model)
    current_turn_budget.set(budget)
    return budget


@dataclass(frozen=True, slots=True)
class Closing:
    """The end of a call the bound `code` closed, its sentence as the model's final text.
    `after_text` says the call had streamed answer text. `sent` is false for a call closed before
    it sent anything.
    """

    code: StopCode
    sentence: str
    after_text: bool
    sent: bool = True

    @property
    def shown(self) -> str:
        return f"\n\n{self.sentence}" if self.after_text else self.sentence

    @property
    def content(self) -> types.Content:
        return types.Content(role="model", parts=[types.Part(text=self.sentence)])


async def bounded_by(
    budget: TurnBudget | None,
    request: Callable[[], AsyncGenerator[Chunk]],
) -> AsyncGenerator[Chunk | Closing]:
    """The chunks of one streamed model call, kept to `budget`. `request` must open the call afresh
    each time. A call a bound closes ends on one `Closing`, after the chunks it delivered.

    Raises:
        FirstChunkLate: the call missed its first-chunk deadline and the
            request is on the budget's fallback model.
    """
    if budget is None:
        async with aclosing(request()) as responses:
            async for response in responses:
                yield response
        return

    if (spent := budget.spent_bound()) is not None:
        budget.close(spent)
        yield replace(_closing(spent, after_text=False), sent=False)
        return
    budget.model_calls += 1
    span = trace.get_current_span()
    while True:
        may_retry = not budget.retry_spent
        opened = budget.clock()
        first_chunk_by = opened + budget.first_chunk_s
        delivered = False
        delivered_text = False
        delivered_thought = False
        streamed = 0.0
        gaps: list[float] = []
        cut: StopCode | None = None
        retry = False
        try:
            async with aclosing(request()) as responses:
                while True:
                    # Only the waits on the stream count as model time, since the caller runs its
                    # work while this generator sits at its yield.
                    wall_left, model_left = budget.wall_left(), budget.model_time_left()
                    before = budget.clock()
                    first_chunk_left = first_chunk_by - before
                    waits_for_first = (
                        may_retry
                        and not delivered
                        and first_chunk_left < min(wall_left, model_left)
                    )
                    limit = first_chunk_left if waits_for_first else min(wall_left, model_left)
                    timeout = asyncio.timeout(max(limit, 0.0))
                    try:
                        async with timeout:
                            response = await anext(responses)
                    except StopAsyncIteration:
                        return
                    except TimeoutError:
                        if not timeout.expired():
                            raise
                        if waits_for_first:
                            retry = True
                        else:
                            cut = (
                                StopCode.TURN_WALL_TIME_SPENT
                                if wall_left <= model_left
                                else StopCode.TURN_MODEL_TIME_SPENT
                            )
                        break
                    finally:
                        budget.model_time_spent += budget.clock() - before
                    waited = round(budget.clock() - before, 3)
                    streamed += waited
                    if not delivered:
                        _record_first_chunk(span, seconds=waited)
                    else:
                        gaps.append(waited)
                        _record_chunk_gaps(span, gaps)
                    delivered = True
                    if not delivered_thought and _has_thought(response):
                        delivered_thought = True
                        _record_streamed(span, "dfo.model.first_thought_s", seconds=streamed)
                    if not delivered_text and has_answer_text(response):
                        delivered_text = True
                        _record_streamed(span, "dfo.model.first_text_s", seconds=streamed)
                    _record_thoughts_tokens(span, response)
                    yield response
        except asyncio.CancelledError:
            _mark_failed(span, "cancelled")
            raise
        if retry and budget.fallback_model is not None:
            waited = round(budget.clock() - opened, 3)
            budget.switch(waited_s=waited)
            if span.is_recording():
                span.add_event(
                    "dfo.model.fallback",
                    {
                        "dfo.model.to": budget.fallback_model,
                        "dfo.model.first_chunk_s": budget.first_chunk_s,
                    },
                )
            raise FirstChunkLate
        if retry:
            budget.retry_spent = True
            if span.is_recording():
                span.add_event(
                    "dfo.model.first_chunk_timeout",
                    {"dfo.model.first_chunk_s": budget.first_chunk_s},
                )
            continue
        assert cut is not None
        _mark_failed(span, cut.value)
        budget.close(cut)
        yield _closing(cut, after_text=delivered_text)
        return


def _closing(code: StopCode, *, after_text: bool) -> Closing:
    return Closing(code=code, sentence=refusal_sentence({"code": code}), after_text=after_text)


def chunk_parts(chunk: Chunk) -> list[types.Part]:
    """The parts of the first candidate, the one Pydantic AI reads."""
    if not chunk.candidates or chunk.candidates[0].content is None:
        return []
    return chunk.candidates[0].content.parts or []


def has_answer_text(chunk: Chunk) -> bool:
    """Answer text is streamed to the user, and thought summaries are not."""
    return any(part.text and not part.thought for part in chunk_parts(chunk))


def _has_thought(chunk: Chunk) -> bool:
    return any(part.text and part.thought for part in chunk_parts(chunk))


def _record_streamed(span: trace.Span, key: str, *, seconds: float) -> None:
    """Stamp `key` with the time this attempt waited on the stream. The caller's time at the yield
    is left out, so the first-chunk, first-thought and first-text times compare and tell a model
    thinking from a provider queueing.
    """
    if span.is_recording():
        span.set_attribute(key, round(seconds, 3))


def _record_thoughts_tokens(span: trace.Span, response: Chunk) -> None:
    usage = response.usage_metadata
    if usage is not None and usage.thoughts_token_count is not None and span.is_recording():
        span.set_attribute("dfo.model.thoughts_token_count", usage.thoughts_token_count)


def _record_chunk_gaps(span: trace.Span, gaps: list[float]) -> None:
    """Stamp the gaps between chunks so far. It is rewritten at each chunk, so a span that ends
    before the stream does still has them.
    """
    if span.is_recording():
        span.set_attribute("dfo.model.chunk_gaps_s", gaps)


def _record_first_chunk(span: trace.Span, *, seconds: float) -> None:
    if span.is_recording():
        span.set_attribute(COMPLETION_START_TIME, json.dumps(datetime.now(UTC).isoformat()))
        span.set_attribute("dfo.model.first_chunk_s", round(seconds, 3))


def _mark_failed(span: trace.Span, reason: str) -> None:
    if span.is_recording():
        span.set_status(Status(StatusCode.ERROR, reason))


__all__ = [
    "COMPLETION_START_TIME",
    "Chunk",
    "Closing",
    "FirstChunkLate",
    "ModelSwitched",
    "TurnBudget",
    "bounded_by",
    "chunk_parts",
    "current_turn_budget",
    "has_answer_text",
    "start_turn_budget",
]
