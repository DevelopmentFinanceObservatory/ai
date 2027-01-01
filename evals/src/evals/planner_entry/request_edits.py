"""The planner's model requests, an arm's edits to them, and the probe that notes each call."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any, cast

from google.genai import Client, types
from google.genai.client import AsyncClient
from harness.agents.models.gemini_wire import model_retry_options
from testkit.harness.scripted import instruction_text


@dataclass
class ModelRequest:
    """One request the planner's model client is sent, in google-genai's types.

    The planner sends the system instruction as a string and every declaration in
    one `Tool` (`harness.agents.models.gemini_wire.in_canonical_form`). `system_text` reads that
    string, and `declarations` reads the declarations whichever `Tool` holds them.
    """

    model: str
    contents: list[types.Content]
    config: types.GenerateContentConfig

    @property
    def system_text(self) -> str:
        return instruction_text(self.config.system_instruction)

    @property
    def declarations(self) -> dict[str, types.FunctionDeclaration]:
        """Each is the request's object, so an edit may change it in place."""
        return {
            declaration.name: declaration
            for tool in self.config.tools or []
            if isinstance(tool, types.Tool)
            for declaration in tool.function_declarations or []
            if declaration.name is not None
        }


# Changes the request in place.
RequestEdit = Callable[[ModelRequest], None]


# Unknown, and left so when the entry ends before the whole answer arrives, as on a timeout.
_UNFINISHED_CALL: dict[str, Any] = {
    "prompt_tokens": None,
    "cached_tokens": None,
    "output_tokens": None,
    "thinking_tokens": None,
    "latency_s": None,
}


@dataclass
class Probe:
    """Each request the planner's model client was sent, and each model call's tokens and latency.

    A call stays open from its first send until a whole answer arrives or the entry's next request
    starts. A send while one is open is a first-chunk resend, so it is the same call, timed from its
    first send. A call whose answer never arrived keeps its usage unknown.
    """

    requests: list[ModelRequest] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    _started: float = 0.0
    _answering: bool = False

    def client(self, client: Client, *, edits: Sequence[RequestEdit] = ()) -> Client:
        """`client` itself is left unchanged."""
        return _ProbedClient(client, _ProbedModels(client.aio.models, self, edits))

    def next_request(self) -> None:
        """No call stays open across two requests."""
        self._answering = False

    def _sent(self, request: ModelRequest) -> None:
        self.requests.append(request)
        if self._answering:
            return
        self._answering = True
        self._started = time.perf_counter()
        self.calls.append(dict(_UNFINISHED_CALL))

    def _answered(self, usage: types.GenerateContentResponseUsageMetadata | None) -> None:
        self._answering = False
        if usage is None:
            return
        self.calls[-1] = {
            "prompt_tokens": usage.prompt_token_count or 0,
            "cached_tokens": usage.cached_content_token_count or 0,
            "output_tokens": usage.candidates_token_count or 0,
            "thinking_tokens": usage.thoughts_token_count or 0,
            "latency_s": round(time.perf_counter() - self._started, 3),
        }

    async def _watched(
        self, stream: AsyncIterator[types.GenerateContentResponse]
    ) -> AsyncIterator[types.GenerateContentResponse]:
        """A stream that raised or that its reader cut leaves the call open for a resend."""
        usage = None
        async with aclosing(cast(AsyncGenerator[types.GenerateContentResponse], stream)) as chunks:
            async for chunk in chunks:
                usage = chunk.usage_metadata or usage
                yield chunk
        self._answered(usage)


def _edited(
    model: str,
    contents: list[types.Content],
    config: types.GenerateContentConfig,
    edits: Sequence[RequestEdit],
) -> ModelRequest:
    request = ModelRequest(
        model=model,
        contents=[content.model_copy(deep=True) for content in contents],
        config=config.model_copy(deep=True),
    )
    for edit in edits:
        edit(request)
    return request


class _ProbedModels:
    def __init__(self, models: Any, probe: Probe, edits: Sequence[RequestEdit]) -> None:
        self._models = models
        self._probe = probe
        self._edits = tuple(edits)

    async def generate_content_stream(
        self, *, model: str, contents: Any, config: Any = None
    ) -> AsyncIterator[types.GenerateContentResponse]:
        request = _edited(
            model,
            [types.Content.model_validate(content) for content in contents],
            types.GenerateContentConfig.model_validate(config or {}),
            self._edits,
        )
        self._probe._sent(request)
        if self._edits:
            model, contents, config = request.model, request.contents, request.config
        stream = await self._models.generate_content_stream(
            model=model, contents=contents, config=config
        )
        return self._probe._watched(stream)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._models, name)


class _ProbedAsyncClient:
    def __init__(self, aio: AsyncClient, models: _ProbedModels) -> None:
        self._aio = aio
        self.models = models

    def __getattr__(self, name: str) -> Any:
        return getattr(self._aio, name)


class _ProbedClient(Client):
    """`client` with `_ProbedAsyncClient` as its `aio`.

    Built without `Client.__init__`. The wrapped client stays open when this one is collected.
    """

    def __init__(self, client: Client, models: _ProbedModels) -> None:
        self._client = client
        self._probed_aio = _ProbedAsyncClient(client.aio, models)

    @property
    def aio(self) -> AsyncClient:
        return cast(AsyncClient, self._probed_aio)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def __del__(self) -> None:
        pass


def live_client() -> Client:
    """Retries HTTP errors as the served planner's model does."""
    return Client(http_options=types.HttpOptions(retry_options=model_retry_options()))
