"""The minimal planner's requests on the wire, pinned (`harness.agents.host.adapter`).

Each scenario runs a Studio planner entry over a recorded planner-entry task with the
model scripted, and keeps every request the planner's client was sent, after
`harness.agents.models.gemini_wire.GeminiStream` put it in its one form: the model, the contents
and the config. `fixtures/agents/minimal_planner_wire.json` holds each scenario's requests;
a run that sends other bytes fails, and `MINIMAL_WIRE_RECORD=1` writes the file from
the run instead. A call of a tool the planner does not declare is answered with an
`unknown_tool` problem (`undeclared-tool`).

Two things are left out of the comparison (`_compared`), since the model reads
neither:

- the HTTP headers Pydantic AI sets on every request (`User-Agent`, `Content-Type`);
- the placeholder thought signature Pydantic AI gives a replayed function call that
  arrived with none, the first of its response (`_PLACEHOLDER_SIGNATURE`). Gemini
  signs the first call of every response and refuses a request replaying one
  unsigned, so only a scripted call arrives without one.
"""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from evals.planner_entry import validate
from google.genai import types
from harness.agents.planner import run as minimal_agent
from harness.turn.node import Next, Pause

from ...support.agents.minimal_planner import (
    UNKNOWN_READ,
    _text_answer,
    _Turn,
)
from ...support.agents.planner_entry import MALAWI, MALAWI_PROGRAM

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "agents" / "minimal_planner_wire.json"
# Pydantic AI's stand-in signature, base64 as the request's JSON holds it.
_PLACEHOLDER_SIGNATURE = base64.b64encode(b"skip_thought_signature_validator").decode()
RECORD = os.environ.get("MINIMAL_WIRE_RECORD") == "1"

ASK = {"questions": [{"question": "Which years should the ranking cover?"}]}
SKILL = {"skill_id": "oda-measures"}


def _call(name: str, args: dict[str, Any]) -> types.Part:
    return types.Part.from_function_call(name=name, args=args)


def _thought(text: str, signature: bytes | None) -> types.Part:
    return types.Part(text=text, thought=True, thought_signature=signature)


# Each scenario: the model's responses in order, each as its parts, and the answer the
# turn resumes on once it pauses on an ask, if it does.
SCENARIOS: dict[str, tuple[list[list[types.Part]], dict[str, Any] | None]] = {
    "first-draft": ([[_call("plan", MALAWI_PROGRAM)]], None),
    "problems-then-plan": (
        [[_call("plan", UNKNOWN_READ)], [_call("plan", MALAWI_PROGRAM)]],
        None,
    ),
    "skill-then-plan": (
        [[_call("get_skill", SKILL)], [_call("plan", MALAWI_PROGRAM)]],
        None,
    ),
    "two-calls-in-one-response": (
        [
            [_call("get_skill", SKILL), _call("plan", UNKNOWN_READ)],
            [_call("plan", MALAWI_PROGRAM)],
        ],
        None,
    ),
    "words-then-plan": (
        [[types.Part(text="I will draft the ranking.")], [_call("plan", MALAWI_PROGRAM)]],
        None,
    ),
    "signed-thoughts": (
        [
            [_thought("Weighing the donors.", b"first"), _call("plan", UNKNOWN_READ)],
            [_thought("Fixing the read.", None), _call("plan", MALAWI_PROGRAM)],
        ],
        None,
    ),
    "undeclared-tool": (
        [[_call("search", {"query": "ODA to Malawi"})], [_call("plan", MALAWI_PROGRAM)]],
        None,
    ),
    "ask-then-answer": (
        [[_call("ask_user", ASK)], [_call("plan", MALAWI_PROGRAM)]],
        _text_answer("The last five years."),
    ),
}


class _PartsModel(validate.ScriptedModel):
    """`validate.ScriptedModel` answering each request with the given parts, in one
    chunk carrying the scripted usage."""

    def __init__(self, responses: Sequence[Sequence[types.Part]]) -> None:
        super().__init__([])
        self.responses = [list(parts) for parts in responses]

    async def _answer(self, index: int) -> Any:
        parts = self.responses[index] if index < len(self.responses) else [types.Part(text="done")]
        yield types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=types.Content(role="model", parts=parts),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=validate.SCRIPTED_USAGE,
        )


def _wire(request: Any) -> dict[str, Any]:
    return _compared(
        {
            "model": request.model,
            "contents": [
                content.model_dump(mode="json", exclude_none=True) for content in request.contents
            ],
            "config": request.config.model_dump(mode="json", exclude_none=True),
        }
    )


def _compared(request: dict[str, Any]) -> dict[str, Any]:
    """`request` less what the model does not read (the module docstring)."""
    request["config"].get("http_options", {}).pop("headers", None)
    for content in request["contents"]:
        for part in content.get("parts") or ():
            if "function_call" in part and part.get("thought_signature") == (
                _PLACEHOLDER_SIGNATURE
            ):
                del part["thought_signature"]
    return request


async def _requests(name: str, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    responses, answer = SCENARIOS[name]

    async def page(*_: Any, **__: Any) -> str:
        return "A method note."

    monkeypatch.setattr(minimal_agent, "read_skill_page", page)
    turn = await _Turn.open(MALAWI)
    await turn.script([])
    model = _PartsModel(responses)
    turn.model.client.aio.models.generate_content_stream = model.open
    ended = await turn.run()
    if answer is not None:
        assert isinstance(ended, Pause)
        ended = await turn.resume({}, answer)
    assert isinstance(ended, Next)
    return [_wire(request) for request in model.requests]


@pytest.mark.parametrize("name", list(SCENARIOS))
async def test_the_minimal_planner_sends_the_pinned_requests(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = await _requests(name, monkeypatch)

    if RECORD:
        recorded = json.loads(FIXTURE.read_text()) if FIXTURE.exists() else {}
        recorded[name] = sent
        FIXTURE.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n")
        return
    assert sent == json.loads(FIXTURE.read_text())[name]
