"""A fake genai client for the generative edit tests."""

from __future__ import annotations

from typing import Any

from google.genai import types


class _FakeModels:
    def __init__(self, text: str, usage: types.GenerateContentResponseUsageMetadata | None) -> None:
        self._text = text
        self._usage = usage
        self.contents: list[Any] = []
        self.configs: list[Any] = []

    async def generate_content(self, **kwargs: Any) -> types.GenerateContentResponse:
        self.contents.append(kwargs["contents"])
        self.configs.append(kwargs["config"])
        return types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=[types.Part(text=self._text)]),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=self._usage,
            model_version=kwargs["model"],
        )


class _FakeAio:
    def __init__(self, text: str, usage: types.GenerateContentResponseUsageMetadata | None) -> None:
        self.models = _FakeModels(text, usage)


class FakeClient:
    """Stands in for `google.genai.Client`: only the `.aio.models.
    generate_content` path `_ModelCall._generate` calls is faked."""

    def __init__(
        self, text: str, usage: types.GenerateContentResponseUsageMetadata | None = None
    ) -> None:
        self.aio = _FakeAio(text, usage)
