from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from google.genai import types
from harness.agents.planner.session import answers_record, response_record
from harness.turn import transcript
from harness.turn.store import AgentRecord


def tool_call(call_id: str | None, name: str, args: Mapping[str, Any]) -> types.FunctionCall:
    return types.FunctionCall(id=call_id, name=name, args=dict(args))


def model_response(*calls: types.FunctionCall) -> AgentRecord:
    return response_record([types.Part(function_call=call) for call in calls])


def tool_answers(*answers: tuple[str, str, Mapping[str, Any]]) -> AgentRecord:
    return answers_record(
        [
            types.FunctionResponse(id=call_id, name=name, response=dict(response))
            for call_id, name, response in answers
        ]
    )


def response_event(name: str, response: dict[str, Any]) -> AgentRecord:
    """The record of tool `name`'s answer, in the shape
    `harness.agents.planner.call.answered_since_referral` reads.
    """
    return tool_answers((f"{name}-1", name, response))


def user_answer(interrupt_id: str, answer: Any) -> AgentRecord:
    return transcript.answer(interrupt_id=interrupt_id, round=1, value=cast(Any, answer))


def one_answer(said: Any) -> Any:
    """The value Studio's `/interrupt` route resumes a one-question ask with, for a candidate picked
    or the user's words. Any other value, such as a dismissal, is passed on as it is.
    """
    if isinstance(said, str):
        said = {"text": said}
    if isinstance(said, dict) and "spec_id" in said:
        return {"answers": {"q1": {"kind": "option", "spec_id": said["spec_id"]}}}
    if isinstance(said, dict) and "text" in said:
        return {"answers": {"q1": {"kind": "text", "text": said["text"]}}}
    return said


def turn_pause(kind: str, interrupt_id: str, payload: Mapping[str, Any]) -> AgentRecord:
    return transcript.pause(
        kind=kind, interrupt_id=interrupt_id, round=1, payload=dict(payload), message=""
    )


def merged(*records: AgentRecord) -> AgentRecord:
    (shape,) = {(record.agent, record.kind) for record in records}
    parts = [part for record in records for part in record.body.get("parts") or ()]
    return AgentRecord(agent=shape[0], kind=shape[1], body={**records[0].body, "parts": parts})
